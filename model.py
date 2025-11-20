# model.py
import math
import statistics
import random
from typing import List, Dict, Any


class CloudEnvironment:
    """\
    Modelo inspirado en:
    "Time and Cost Efficient Cloud Resource Allocation for Real-Time Data-Intensive Smart Systems"
    Energies 2020, 13, 5706.

    Simplificación práctica para IntelRR:

    - Conjunto de tareas periódicas e intensivas en datos (vms).
    - Conjunto de recursos de cómputo (servers).
    - Conjunto de recursos de almacenamiento (storage_nodes) y archivos (files).

    Cada solución del GA/PSO asigna cada tarea k a un recurso de cómputo y.
    A partir de esa asignación se calcula, para cada tarea:

        TT_k = EET_k^y + sum_z FT(f_kz)

    donde:
        - EET_k^y : tiempo de ejecución de la tarea k en el recurso y
        - FT(f_kz): tiempo de transferencia del archivo z que la tarea necesita

    La función objetivo combina:
        - makespan (max TT_k)
        - coste total (ejecución + transferencia)
        - penalización por violar deadlines o sobrecargar recursos.
    """

    def __init__(
        self,
        servers: List[Dict[str, Any]],
        vms: List[Dict[str, Any]],
        alpha_time: float = 0.5,
        beta_cost: float = 0.5,
        penalty_factor: float = 1e6,
    ):
        # ----------------------------
        # Recursos de cómputo (servers)
        # ----------------------------
        # Esperamos al menos: cpu_cap, ram_cap, power_idle, power_max
        # Añadimos campos derivados: mips y cost_per_time
        self.servers = []
        for s in servers:
            s = s.copy()
            # MIPS aproximados a partir de cpu_cap
            if "mips" not in s:
                s["mips"] = s.get("cpu_cap", 10) * 1000
            # Coste por unidad de tiempo (normalizado)
            if "cost_per_time" not in s:
                base_cost = 1.0 + 0.05 * s.get("cpu_cap", 10)
                s["cost_per_time"] = base_cost
            self.servers.append(s)

        # ----------------------------
        # Tareas (vms = tasks)
        # ----------------------------
        self.vms = []
        for idx, vm in enumerate(vms):
            vm = vm.copy()

            # Interpretamos cpu_demand como "millones de instrucciones" (MI) si no hay mi
            mi = vm.get("mi", None)
            if mi is None:
                mi = vm.get("cpu_demand", 1) * 1000
            vm["mi"] = mi

            # Modelo de tareas periódicas (real-time)
            if "period" not in vm:
                vm["period"] = random.randint(50, 200)  # periodo arbitrario
            if "deadline" not in vm:
                vm["deadline"] = vm["period"]           # deadline = periodo (modelo RM clásico)

            # Ficheros de datos que requiere la tarea (data-intensive)
            if "files" not in vm:
                # Por simplicidad: 1 fichero por tarea si no se especifica
                vm["files"] = [f"f{idx}"]

            self.vms.append(vm)

        self.num_servers = len(self.servers)
        self.num_vms = len(self.vms)

        # Pesos de la función objetivo
        self.alpha_time = alpha_time   # peso del makespan
        self.beta_cost = beta_cost     # peso del coste
        self.penalty_factor = penalty_factor

        # Construimos modelo de almacenamiento / red
        self._build_default_storage_model()

    # ------------------------------------------------------------------ #
    # Modelo de almacenamiento y red (como sección de data files del paper)
    # ------------------------------------------------------------------ #
    def _build_default_storage_model(self):
        """
        Crea un modelo sencillo de storage y archivos, si el usuario
        no proporciona uno explícito.

        - 3 nodos de almacenamiento.
        - Cada fichero tiene 2 réplicas.
        - Cada storage node tiene response_time y cost_per_mb.
        - Bandwidth entre storage y compute: matriz BW[w][y].
        """
        # Storage nodes (DR)
        self.storage_nodes = []
        for i in range(3):
            node = {
                "id": f"dr{i}",
                "response_time": random.uniform(1.0, 5.0),     # R_w en ms
                "cost_per_mb": random.uniform(0.0005, 0.002),  # coste por MB
            }
            self.storage_nodes.append(node)

        # Archivos (files) y sus réplicas
        file_ids = set()
        for vm in self.vms:
            for fid in vm["files"]:
                file_ids.add(fid)

        self.files = {}
        for fid in file_ids:
            size_mb = random.uniform(100.0, 1000.0)  # tamaño de fichero
            replicas = random.sample(
                range(len(self.storage_nodes)),
                k=min(2, len(self.storage_nodes))
            )
            self.files[fid] = {
                "id": fid,
                "size_mb": size_mb,
                "replicas": replicas,
            }

        # Matriz de bandwidth [storage][server] en MB/s
        self.bandwidth = []
        for w in range(len(self.storage_nodes)):
            row = []
            for y in range(self.num_servers):
                bw = random.uniform(100.0, 1000.0)  # MB/s
                row.append(bw)
            self.bandwidth.append(row)

    # ----------------------------
    # Métodos básicos
    # ----------------------------
    def get_num_servers(self) -> int:
        return self.num_servers

    def get_num_vms(self) -> int:
        return self.num_vms

    # ------------------------------------------------------------------ #
    # Cálculos de tiempos / costes para una tarea (ecuaciones del paper)
    # ------------------------------------------------------------------ #
    def _execution_time(self, task_idx: int, server_idx: int) -> float:
        """
        Tiempo de ejecución EET_k^y de la tarea k en el servidor y.

        Usamos:
            EET = MI_k / MIPS_y
        """
        vm = self.vms[task_idx]
        server = self.servers[server_idx]
        mi_k = vm["mi"]
        mips_y = server["mips"]
        return mi_k / max(1.0, mips_y)

    def _file_transfer_time(self, file_id: str, server_idx: int) -> float:
        """
        Tiempo de transferencia FT(f_kz) de un fichero, usando:

            FT(f_kz) = R_w + Size / BW_wy

        y escogiendo la réplica (storage w) que minimice FT,
        como hace el modelo del artículo.
        """
        f = self.files[file_id]
        best_ft = float("inf")
        for w in f["replicas"]:
            node = self.storage_nodes[w]
            size_mb = f["size_mb"]
            Rw = node["response_time"]          # ms
            bw = self.bandwidth[w][server_idx]  # MB/s
            bw_mb_per_ms = bw / 1000.0
            if bw_mb_per_ms <= 0:
                continue
            transfer_time = size_mb / bw_mb_per_ms
            ft = Rw + transfer_time
            if ft < best_ft:
                best_ft = ft
        return best_ft

    def _task_total_time_and_cost(self, task_idx: int, server_idx: int):
        """
        Calcula TT_k y coste_k para una tarea concreta.

        TT_k = EET_k^y + sum_z FT(f_kz)

        cost_k = coste_ejecución + coste_transferencia
        """
        vm = self.vms[task_idx]
        server = self.servers[server_idx]

        # Tiempo de ejecución
        eet = self._execution_time(task_idx, server_idx)

        # Tiempo de transferencia (suma de todos los ficheros de la tarea)
        total_ft = 0.0
        for fid in vm["files"]:
            total_ft += self._file_transfer_time(fid, server_idx)

        tt_k = eet + total_ft

        # Coste de ejecución
        exec_cost = server["cost_per_time"] * eet

        # Coste de transferencia (escogiendo siempre la réplica más barata)
        transfer_cost = 0.0
        for fid in vm["files"]:
            f = self.files[fid]
            best_cost = float("inf")
            for w in f["replicas"]:
                node = self.storage_nodes[w]
                size_mb = f["size_mb"]
                bw = self.bandwidth[w][server_idx]
                bw_mb_per_ms = bw / 1000.0
                if bw_mb_per_ms <= 0:
                    continue
                transfer_time = size_mb / bw_mb_per_ms
                cost = node["cost_per_mb"] * size_mb + 0.0001 * transfer_time
                if cost < best_cost:
                    best_cost = cost
            transfer_cost += best_cost

        total_cost = exec_cost + transfer_cost
        return tt_k, total_cost

    # ------------------------------------------------------------------ #
    # Función de evaluación (lo que usan GA / PSO)
    # ------------------------------------------------------------------ #
    def evaluate(self, solution: List[int]) -> float:
        """
        Evalúa una solución:

        - Valida asignaciones.
        - Calcula TT_k y cost_k de cada tarea (modelo del paper).
        - Calcula makespan = max TT_k.
        - Suma cost_total.
        - Penaliza:
            * violación de deadlines (TT_k > deadline_k)
            * sobre-utilización (sum EET_k/period_k > 1 en un servidor).

        Devuelve un escalar a MINIMIZAR.
        """
        if len(solution) != self.num_vms:
            raise ValueError("La solución no coincide con el número de tareas (VMs).")

        for s in solution:
            if not (0 <= s < self.num_servers):
                return self.penalty_factor * 10

        task_times = []
        task_costs = []
        deadlines_penalty = 0.0
        util_by_server = [0.0] * self.num_servers

        for k, server_idx in enumerate(solution):
            tt_k, cost_k = self._task_total_time_and_cost(k, server_idx)
            vm = self.vms[k]

            task_times.append(tt_k)
            task_costs.append(cost_k)

            # Utilización U_k^y = EET_k^y / period_k (Rate Monotonic simplificado)
            eet_k = self._execution_time(k, server_idx)
            period_k = vm["period"]
            util_by_server[server_idx] += eet_k / max(1.0, period_k)

            # Penalización por violar deadline
            deadline_k = vm["deadline"]
            if tt_k > deadline_k:
                lateness = (tt_k - deadline_k) / max(1.0, deadline_k)
                deadlines_penalty += self.penalty_factor * lateness

        makespan = max(task_times) if task_times else 0.0
        total_cost = sum(task_costs)

        # Penalización por sobre-utilización (u > 1 en algún servidor)
        util_penalty = 0.0
        for u in util_by_server:
            if u > 1.0:
                util_penalty += self.penalty_factor * (u - 1.0)

        objective = (
            self.alpha_time * makespan +
            self.beta_cost * total_cost +
            deadlines_penalty +
            util_penalty
        )
        return objective

    # ------------------------------------------------------------------ #
    # estimate_power_for_server: compatibilidad con la UI de Streamlit
    # ------------------------------------------------------------------ #
    def estimate_power_for_server(self, server_index: int, cpu_used: float) -> float:
        """
        Estimación de "potencia" asociada a un servidor.

        No afecta a la evaluación de GA/PSO; solo se usa para
        la gráfica de barras en Streamlit. Mezcla:

        - power_idle / power_max (si existen en el server)
        - factor de carga (cpu_used / cpu_cap)
        - cost_per_time del recurso
        """
        if not (0 <= server_index < self.num_servers):
            return 0.0

        server = self.servers[server_index]

        cpu_cap = server.get("cpu_cap", 1.0)
        load_ratio = cpu_used / max(1.0, cpu_cap)
        load_ratio = max(0.0, min(2.0, load_ratio))

        power_idle = server.get("power_idle", 50.0)
        power_max = server.get("power_max", 200.0)
        base_power = power_idle + (power_max - power_idle) * min(1.0, load_ratio)

        cost_factor = server.get("cost_per_time", 1.0)
        return base_power * (0.5 + 0.5 * cost_factor)