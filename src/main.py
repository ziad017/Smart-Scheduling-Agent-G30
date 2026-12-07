import streamlit as st
import pandas as pd

from core import generate_instance, validate_instance


def main():
    st.set_page_config(
        page_title="Job Scheduling Problem Solver",
        page_icon="⚙️",
        layout="wide"
    )

    st.title("Job Scheduling Problem Solver")
    st.write("Compare different algorithms for solving Job Shop Scheduling Problems.")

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

    if st.sidebar.button("Generate Problem"):
        instance = generate_instance(
            int(num_jobs),
            int(num_machines)
        )

        validate_instance(instance)

        st.session_state["instance"] = instance

    if "instance" in st.session_state:
        instance = st.session_state["instance"]

        st.subheader("Generated Problem")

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

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("Generate a problem to get started.")


if __name__ == "__main__":
    main()