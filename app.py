import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import time

from model import CloudEnvironment
from ga import run_ga
from pso import run_pso
from hybrid import run_hybrid


st.set_page_config(page_title="IntelRR Dashboard", layout="wide")

st.title("IntelRR — Optimización de Asignación de VMs")

# Sidebar controls
st.sidebar.header("Configuración del entorno")

with st.sidebar.expander("Servidores (ejemplo)"):
    s1_cpu = st.number_input("Servidor 1 CPU", value=32)
    s1_ram = st.number_input("Servidor 1 RAM", value=64)
    s1_idle = st.number_input("Servidor 1 Power Idle", value=80)
    s1_max = st.number_input("Servidor 1 Power Max", value=200)

    s2_cpu = st.number_input("Servidor 2 CPU", value=32)
    s2_ram = st.number_input("Servidor 2 RAM", value=64)
    s2_idle = st.number_input("Servidor 2 Power Idle", value=80)
    s2_max = st.number_input("Servidor 2 Power Max", value=200)

    s3_cpu = st.number_input("Servidor 3 CPU", value=16)
    s3_ram = st.number_input("Servidor 3 RAM", value=32)
    s3_idle = st.number_input("Servidor 3 Power Idle", value=50)
    s3_max = st.number_input("Servidor 3 Power Max", value=150)

with st.sidebar.expander("Parámetros del algoritmo"):
    algorithm = st.selectbox("Algoritmo", ["GA", "PSO", "Híbrido"])
    ga_pop = st.number_input("GA Población", value=40, min_value=2)
    ga_gen = st.number_input("GA Generaciones", value=40, min_value=1)
    pso_swarm = st.number_input("PSO Swarm", value=30, min_value=2)
    pso_iter = st.number_input("PSO Iterations", value=40, min_value=1)

run_button = st.sidebar.button("Ejecutar")

# Build environment
servers = [
    {"cpu_cap": int(s1_cpu), "ram_cap": int(s1_ram), "power_idle": float(s1_idle), "power_max": float(s1_max)},
    {"cpu_cap": int(s2_cpu), "ram_cap": int(s2_ram), "power_idle": float(s2_idle), "power_max": float(s2_max)},
    {"cpu_cap": int(s3_cpu), "ram_cap": int(s3_ram), "power_idle": float(s3_idle), "power_max": float(s3_max)},
]

# Example VMs
vms = [
    {"cpu_demand": 4, "ram_demand": 8, "load": 1.0},
    {"cpu_demand": 8, "ram_demand": 16, "load": 1.5},
    {"cpu_demand": 6, "ram_demand": 12, "load": 1.2},
    {"cpu_demand": 2, "ram_demand": 4, "load": 0.8},
    {"cpu_demand": 10, "ram_demand": 20, "load": 1.8},
    {"cpu_demand": 4, "ram_demand": 8, "load": 1.1},
    {"cpu_demand": 6, "ram_demand": 12, "load": 1.3},
    {"cpu_demand": 2, "ram_demand": 4, "load": 0.9},
]

env = CloudEnvironment(servers, vms)

# Placeholders for outputs
col1, col2 = st.columns([2, 1])

with col1:
    st.header("Resultados")
    result_area = st.empty()

with col2:
    st.header("Resumen")
    summary_area = st.empty()

if run_button:
    start = time.time()
    if algorithm == "GA":
        best, best_fit, history = run_ga(env, pop_size=int(ga_pop), generations=int(ga_gen))
        title = "GA"
    elif algorithm == "PSO":
        best, best_fit, history = run_pso(env, swarm_size=int(pso_swarm), iterations=int(pso_iter))
        title = "PSO"
    else:
        res = run_hybrid(env, ga_generations=int(ga_gen), ga_pop_size=int(ga_pop), pso_iterations=int(pso_iter), pso_swarm_size=int(pso_swarm))
        best = res["best_pso"] if isinstance(res, dict) else res
        best_fit = res["best_pso_fit"] if isinstance(res, dict) else env.evaluate(best)
        history = res.get("history", {}) if isinstance(res, dict) else {}
        title = "Híbrido"

    elapsed = time.time() - start

    # Show assignment table
    df = pd.DataFrame({
        "VM": [f"VM_{i}" for i in range(len(best))],
        "Servidor": best,
    })

    result_area.subheader(f"Mejor solución — {title}")
    result_area.write(df)
    result_area.write(f"Fitness: {best_fit:.4f} — Tiempo: {elapsed:.2f}s")

    # Plot history if available
    if isinstance(history, dict) and "best" in history:
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=history["best"], mode="lines+markers", name="Best"))
        fig.update_layout(title="Historial de fitness (mejor)", xaxis_title="Iteración", yaxis_title="Fitness")
        result_area.plotly_chart(fig, use_container_width=True)

    # Summary
    summary_area.metric("Fitness", f"{best_fit:.4f}")
    server_loads = []
    for s_idx in range(env.get_num_servers()):
        load = sum([v["cpu_demand"] for i, v in enumerate(vms) if best[i] == s_idx])
        server_loads.append(load)

    summary_area.bar_chart(pd.DataFrame({"Carga CPU": server_loads}))

    st.success("Ejecución completada")

    st.markdown("---")
    st.subheader("Asignación detallada")
    alloc = pd.DataFrame({
        "VM": [f"VM_{i}" for i in range(len(best))],
        "Servidor": best,
        "CPU_demand": [v["cpu_demand"] for v in vms],
        "RAM_demand": [v["ram_demand"] for v in vms],
    })
    st.dataframe(alloc)

    st.subheader("Energía y penalizaciones (evaluación)")
    energies = [env.estimate_power_for_server(i, alloc[alloc.Servidor == i]["CPU_demand"].sum()) for i in range(env.get_num_servers())]
    energy_df = pd.DataFrame({"Servidor": list(range(env.get_num_servers())), "Energy": energies})
    st.plotly_chart(go.Figure(data=[go.Bar(x=energy_df.Servidor, y=energy_df.Energy)]), use_container_width=True)

    st.info("Puedes ajustar parámetros en la barra lateral y volver a ejecutar.")


# Footer
st.sidebar.markdown("---")
st.sidebar.write("IntelRR — Interfaz de visualización")


