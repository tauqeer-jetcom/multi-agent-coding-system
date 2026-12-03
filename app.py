import streamlit as st
import json
import os
from pathlib import Path
import sys

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from multi_agent_coder.crew import run_coding_pipeline

st.set_page_config(
    page_title="Multi-Agent Coding System (CrewAI)",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Multi-Agent Coding System (CrewAI)")
st.markdown("A 3-agent sequential coding pipeline built with **CrewAI**, featuring **Planner**, **Coder**, and **Tester/Debugger** agents with sandboxed execution and live tracing.")

# Sidebar configuration
st.sidebar.header("Configuration")
model_name = st.sidebar.text_input("Model Name", value="gemini/gemini-2.5-flash", help="LiteLLM model identifier")
max_iter = st.sidebar.slider("Max Tester Iterations", min_value=1, max_value=10, value=5)
timeout_sec = st.sidebar.slider("Sandbox Timeout (s)", min_value=1, max_value=30, value=10)

DEFAULT_GOAL = (
    "Write a Python function `merge_intervals(intervals)` that merges overlapping "
    "[start, end] intervals, handling unsorted input, empty lists, and single-point intervals."
)

goal = st.text_area("Coding Goal / Task Description", value=DEFAULT_GOAL, height=100)

if st.button("🚀 Run Coding Pipeline", type="primary"):
    with st.spinner("Running 3-Agent CrewAI Pipeline (Planner -> Coder -> Tester)..."):
        # Set env variables for the run
        os.environ["MODEL_NAME"] = model_name
        os.environ["MAX_TESTER_ITERATIONS"] = str(max_iter)
        os.environ["SANDBOX_TIMEOUT_SECONDS"] = str(timeout_sec)
        
        try:
            trace = run_coding_pipeline(user_goal=goal, model=model_name, verbose=False)
            
            if trace.status == "success":
                st.success(f"Pipeline completed successfully in {trace.latency_ms} ms! (Trace ID: `{trace.trace_id}`)")
            else:
                st.error(f"Pipeline failed: {trace.error}")

            # Display results in tabs
            tab1, tab2, tab3, tab4 = st.tabs(["✨ Final Code", "📋 Technical Plan", "🛠️ Tool Calls & Trace", "📊 Raw Logs"])
            
            with tab1:
                st.subheader("Verified Final Output")
                st.code(trace.final_output, language="python")
                
            with tab2:
                st.subheader("Planner Output")
                if trace.plan_output:
                    st.json(trace.plan_output)
                else:
                    st.info("No plan output captured.")
                    
            with tab3:
                st.subheader(f"Execution Trace ({len(trace.tool_calls)} tool calls)")
                for idx, tc in enumerate(trace.tool_calls, 1):
                    with st.expander(f"Tool Call #{idx}: `{tc.tool_name}` (Exit Code: {tc.exit_code})"):
                        st.write(tc)
                        st.markdown("**Executed code:**")
                        st.markdown("**Executed code:**")
                        if hasattr(tc, 'input'):
                            st.code(str(tc.input), language="python")
                        elif hasattr(tc, 'arguments'):
                            st.code(str(tc.arguments), language="python")
                        elif hasattr(tc, 'args'):
                            st.code(str(tc.args), language="python")
                        else:
                            st.write(tc) # Fallback: just print the whole object
                            
                        st.markdown("**Stdout:**")
                        if hasattr(tc, 'result'):
                            st.code(str(tc.result))
                        elif hasattr(tc, 'output'):
                            st.code(str(tc.output))
                        else:
                            st.write("Result data not found.")
                            
            with tab4:
                st.subheader("Trace JSON Record")
                st.json(trace.model_dump())
                
        except Exception as e:
            st.exception(e)

# Section for viewing existing trace history
st.markdown("---")
st.subheader("📁 Pipeline History (`traces/pipeline_traces.jsonl`)")
trace_file = Path("traces/pipeline_traces.jsonl")
if trace_file.exists():
    traces = []
    with open(trace_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    traces.append(json.loads(line))
                except Exception:
                    pass
    if traces:
        st.write(f"Found {len(traces)} recorded run(s).")
        for t in reversed(traces[-5:]): # show last 5
            with st.expander(f"Run: {t.get('user_goal', 'Unknown Goal')} ({t.get('status')}) - {t.get('timestamp')}"):
                st.json(t)
    else:
        st.info("Trace file is empty.")
else:
    st.info("No trace file found yet. Run a pipeline above to generate traces!")
