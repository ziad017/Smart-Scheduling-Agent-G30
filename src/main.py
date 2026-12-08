import time
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from core import (
    generate_instance,
    validate_instance,
    validate_schedule
)

from benchmark import (
    temporary_backtracking,
    temporary_genetic,
    temporary_memetic
)


def create_manual_instance(num_jobs, num_machines):
    """
    Allow users to manually enter job operations.
    Each job must contain one operation on every machine.
    """
    rows = []

    for job in range(num_jobs):
        for operation in range(num_machines):
            rows.append({
                "Job": job + 1,
                "Operation": operation + 1,
                "Machine": operation + 1,
                "Processing Time": 1
            })

    df = pd.DataFrame(rows)

    st.subheader("Enter Problem Operations")

    edited_df = st.data_editor(
        df,
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
        disabled=["Job", "Operation"],
        key=f"manual_problem_editor_{num_jobs}_{num_machines}"
    )

    if st.button("Save Manual Problem"):
        try:
            jobs = [[] for _ in range(num_jobs)]

            for _, row in edited_df.iterrows():
                job_index = int(row["Job"]) - 1
                machine = int(row["Machine"]) - 1
                processing_time = int(row["Processing Time"])

                if not 0 <= machine < num_machines:
                    raise ValueError("Machine number is out of range.")

                if processing_time <= 0:
                    raise ValueError("Processing time must be positive.")

                jobs[job_index].append({
                    "machine": machine,
                    "processing_time": processing_time
                })

            instance = {
                "num_jobs": num_jobs,
                "num_machines": num_machines,
                "jobs": jobs
            }

            validate_instance(instance)
            st.session_state["instance"] = instance
            st.success("Manual problem saved successfully!")

        except (ValueError, TypeError, KeyError) as error:
            st.error(f"Invalid problem: {error}")


def main():
    """Run the Streamlit web interface for the Job Scheduling Problem Solver."""
    st.set_page_config(
        page_title="Job Scheduling Problem Solver",
        page_icon="⚙️",
        layout="wide"
    )

    st.title("Job Scheduling Problem Solver")
    st.write(
        "Compare different algorithms for solving "
        "Job Shop Scheduling Problems."
    )

    st.sidebar.header("Problem Configuration")

    num_jobs = st.sidebar.number_input(
        "Number of Jobs",
        min_value=1,
        max_value=100,
        value=5
    )

    num_machines = st.sidebar.number_input(
        "Number of Machines",
        min_value=1,
        max_value=50,
        value=3
    )

    input_method = st.sidebar.radio(
        "Choose Input Method",
        ["Random Generation", "Manual Input"]
    )

    if input_method == "Random Generation":
        if st.sidebar.button("Generate Problem"):
            instance = generate_instance(
                int(num_jobs),
                int(num_machines)
            )
            validate_instance(instance)
            st.session_state["instance"] = instance
    else:
        create_manual_instance(
            int(num_jobs),
            int(num_machines)
        )

    if "instance" in st.session_state:
        instance = st.session_state["instance"]

        st.subheader("Problem Details")

        col1, col2 = st.columns(2)
        col1.metric("Number of Jobs", instance["num_jobs"])
        col2.metric("Number of Machines", instance["num_machines"])

        rows = []
        for job_index, operations in enumerate(instance["jobs"]):
            for op_index, operation in enumerate(operations):
                rows.append({
                    "Job": job_index + 1,
                    "Operation": op_index + 1,
                    "Machine": operation["machine"] + 1,
                    "Processing Time": operation["processing_time"]
                })

        st.subheader("Operations Details")
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Algorithm selection
        st.subheader("Algorithm Selection")

        algorithm_options = {
            "Backtracking": temporary_backtracking,
            "Genetic Algorithm": temporary_genetic,
            "Memetic Algorithm": temporary_memetic
        }

        selected_algorithm = st.selectbox(
            "Choose an Algorithm",
            list(algorithm_options.keys())
        )

        # Run selected algorithm
        if st.button("Run Algorithm"):
            algorithm_function = algorithm_options[selected_algorithm]

            try:
                with st.spinner("Running algorithm..."):
                    start_t = time.perf_counter()
                    result = algorithm_function(instance)
                    elapsed_ms = (time.perf_counter() - start_t) * 1000

                runtime_ms = result.get("runtime_ms", 0) or round(elapsed_ms, 3)

                validate_schedule(instance, result["schedule"])

                st.success(
                    f"{selected_algorithm} completed! Schedule validation passed."
                )

                # Performance results
                st.subheader("Performance Results")
                col1, col2, col3 = st.columns(3)
                col1.metric("Makespan", result["makespan"])
                col2.metric("Runtime (ms)", round(runtime_ms, 3))
                col3.metric("Iterations", result.get("iterations", 0))

                # Schedule details
                st.subheader("Schedule Details")

                schedule_df = pd.DataFrame(result["schedule"])[
                    ["job", "operation", "machine", "start_time", "end_time"]
                ]

                schedule_df["job"] += 1
                schedule_df["operation"] += 1
                schedule_df["machine"] += 1
                schedule_df["duration"] = (
                    schedule_df["end_time"] - schedule_df["start_time"]
                )

                schedule_df.columns = [
                    "Job",
                    "Operation",
                    "Machine",
                    "Start Time",
                    "End Time",
                    "Duration"
                ]

                st.dataframe(
                    schedule_df,
                    use_container_width=True,
                    hide_index=True
                )

                # Export schedule as CSV
                st.download_button(
                    label="Export Schedule as CSV",
                    data=schedule_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{selected_algorithm.lower().replace(' ', '_')}_schedule.csv",
                    mime="text/csv"
                )

                # Gantt Chart
                st.subheader("Gantt Chart")

                schedule = result["schedule"]
                colors = plt.cm.tab10.colors

                fig, ax = plt.subplots(figsize=(12, 5))

                for operation in schedule:
                    job = operation["job"]
                    machine = operation["machine"]
                    start = operation["start_time"]
                    end = operation["end_time"]
                    duration = end - start

                    ax.barh(
                        machine + 1,
                        duration,
                        left=start,
                        color=colors[job % len(colors)],
                        edgecolor="black"
                    )

                    ax.text(
                        start + duration / 2,
                        machine + 1,
                        f"J{job + 1}-O{operation['operation'] + 1}",
                        ha="center",
                        va="center",
                        color="black",
                        fontsize=9,
                        fontweight="bold"
                    )

                ax.set_xlabel("Time")
                ax.set_ylabel("Machine")
                ax.set_title(f"{selected_algorithm} - Gantt Chart")
                ax.set_yticks(range(1, instance["num_machines"] + 1))
                ax.set_yticklabels([
                    f"Machine {i}"
                    for i in range(1, instance["num_machines"] + 1)
                ])
                ax.grid(axis="x", linestyle="--", alpha=0.5)

                st.pyplot(fig)
                plt.close(fig)

                # Solving process / history (if provided by algorithm)
                history = result.get("history", [])
                if history:
                    with st.expander("View Solving Process / Progress History"):
                        st.write(history)

            except Exception as error:
                st.error(f"Algorithm execution failed: {error}")

       # Compare all algorithms
        if st.button("Compare All Algorithms"):
            comparison_results = []

            with st.spinner("Comparing all algorithms..."):
                for algorithm_name, algorithm_function in algorithm_options.items():
                    try:
                        start_t = time.perf_counter()
                        result = algorithm_function(instance)
                        elapsed_ms = (time.perf_counter() - start_t) * 1000
                        runtime_ms = result.get("runtime_ms", 0) or round(elapsed_ms, 3)

                        validate_schedule(instance, result["schedule"])

                        comparison_results.append({
                            "Algorithm": algorithm_name,
                            "Makespan": result["makespan"],
                            "Runtime (ms)": round(runtime_ms, 3),
                            "Iterations": result.get("iterations", 0),
                            "Status": "Success"
                        })

                    except Exception as error:
                        comparison_results.append({
                            "Algorithm": algorithm_name,
                            "Makespan": None,
                            "Runtime (ms)": None,
                            "Iterations": None,
                            "Status": f"Failed: {error}"
                        })

            comparison_df = pd.DataFrame(comparison_results)

            st.subheader("Algorithm Comparison")
            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                label="Export Comparison as CSV",
                data=comparison_df.to_csv(index=False).encode("utf-8"),
                file_name="algorithm_comparison.csv",
                mime="text/csv"
            )

            valid_df = comparison_df[comparison_df["Status"] == "Success"]

            if not valid_df.empty:
                best_row = valid_df.loc[valid_df["Makespan"].idxmin()]
                st.success(
                    f"Best Algorithm by Makespan: "
                    f"{best_row['Algorithm']} ({int(best_row['Makespan'])})"
                )

                # Comparison Charts (Makespan & Runtime)
                st.subheader("Visual Comparison")

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
                bar_colors = ["#4C72B0", "#55A868", "#C44E52"]

                # Chart 1: Makespan Comparison
                bars1 = ax1.bar(
                    valid_df["Algorithm"],
                    valid_df["Makespan"],
                    color=bar_colors[:len(valid_df)],
                    edgecolor="black",
                    width=0.5
                )
                ax1.set_title("Makespan Comparison (Lower is Better)", fontweight="bold")
                ax1.set_ylabel("Makespan")
                ax1.grid(axis="y", linestyle="--", alpha=0.5)
                max_mk = valid_df["Makespan"].max()
                ax1.set_ylim(0, max_mk * 1.2 if max_mk > 0 else 1)
                ax1.bar_label(bars1, padding=3, fontweight="bold")

                # Chart 2: Runtime Comparison
                bars2 = ax2.bar(
                    valid_df["Algorithm"],
                    valid_df["Runtime (ms)"],
                    color=bar_colors[:len(valid_df)],
                    edgecolor="black",
                    width=0.5
                )
                ax2.set_title("Runtime Comparison (Lower is Better)", fontweight="bold")
                ax2.set_ylabel("Runtime (ms)")
                ax2.grid(axis="y", linestyle="--", alpha=0.5)
                max_rt = valid_df["Runtime (ms)"].max()
                ax2.set_ylim(0, max_rt * 1.2 if max_rt > 0 else 1)
                ax2.bar_label(bars2, fmt="%.2f", padding=3, fontweight="bold")

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            else:
                st.warning("All algorithms failed.")

    else:
        st.info("Generate or enter a problem to get started.")


if __name__ == "__main__":
    main()