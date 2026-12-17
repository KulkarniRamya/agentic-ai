"""CrewAI Researcher -> Writer -> Reviewer workflow with local Ollama + Streamlit."""
import os
os.environ["OTEL_SDK_DISABLED"] = "true"  # stop CrewAI telemetry noise

import requests
import streamlit as st
from crewai import Agent, Task, Crew, Process, LLM

OLLAMA_URL = "http://localhost:11434"
MODEL = "ollama/llama3.2"  # change to any model you've pulled


def ollama_ok() -> bool:
    """Check Ollama is running (handles model-connection errors)."""
    try:
        return requests.get(f"{OLLAMA_URL}/api/tags", timeout=3).status_code == 200
    except requests.RequestException:
        return False


def build_crew(topic: str) -> Crew:
    llm = LLM(model=MODEL, base_url=OLLAMA_URL, temperature=0.4)

    # ---- Agents: role, goal, backstory ----
    researcher = Agent(
        role="Senior Researcher",
        goal=f"Prepare an accurate, evidence-based brief on: {topic}",
        backstory="You are a meticulous analyst who separates facts from "
                  "speculation and always notes how confident you are in each point.",
        llm=llm, allow_delegation=False, verbose=True,
    )
    writer = Agent(
        role="Technical Writer",
        goal="Turn a research brief into a clear, structured report in Markdown",
        backstory="You are an experienced writer who organizes ideas into "
                  "headings, short paragraphs and bullet points without inventing facts.",
        llm=llm, allow_delegation=False, verbose=True,
    )
    reviewer = Agent(
        role="Quality Reviewer",
        goal="Check the report for clarity, completeness, evidence use and "
             "unsupported claims, then return a refined final version",
        backstory="You are a strict editor. You remove or flag claims that the "
                  "research brief does not support and fix unclear writing.",
        llm=llm, allow_delegation=False, verbose=True,
    )

    # ---- Tasks: one per agent, with expected output ----
    research_task = Task(
        description=f"Research the topic '{topic}'. List key facts, background, "
                    "current trends, and caveats. Mark anything uncertain.",
        expected_output="An evidence brief with 8-12 bullet points grouped by theme.",
        agent=researcher,
    )
    write_task = Task(
        description="Using the research brief, write a structured report: "
                    "Title, Introduction, 3-4 body sections, Conclusion.",
        expected_output="A well-structured report in Markdown.",
        agent=writer,
        context=[research_task],  # Researcher output -> Writer
    )
    review_task = Task(
        description="Review the report against the research brief for clarity, "
                    "completeness, evidence usage and unsupported claims. "
                    "Fix problems and return the refined final report.",
        expected_output="The final refined report in Markdown, followed by a "
                        "short 'Reviewer Notes' section listing what was changed.",
        agent=reviewer,
        context=[research_task, write_task],  # both earlier outputs -> Reviewer
    )

    return Crew(
        agents=[researcher, writer, reviewer],
        tasks=[research_task, write_task, review_task],
        process=Process.sequential,
        verbose=True,
    )


# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="Research Crew", page_icon="📝")
st.title("📝 Researcher → Writer → Reviewer")
st.caption(f"Powered by CrewAI + local Ollama ({MODEL})")

topic = st.text_input("Research topic", placeholder="e.g. Impact of AI agents on software testing")

if st.button("Generate report", type="primary"):
    if not topic.strip():
        st.warning("Please enter a topic first.")
    elif not ollama_ok():
        st.error("Cannot reach Ollama. Start it with `ollama serve` and make sure "
                 f"the model is pulled (`ollama pull {MODEL.split('/')[1]}`).")
    else:
        try:
            with st.spinner("Agents are working... (can take a few minutes)"):
                result = build_crew(topic.strip()).kickoff()
            report = result.raw
            st.session_state["report"] = report
            st.session_state["topic"] = topic.strip()
        except Exception as e:
            st.error(f"Something went wrong while running the crew: {e}")

if "report" in st.session_state:
    st.markdown("---")
    st.markdown(st.session_state["report"])
    st.download_button(
        "⬇️ Download report (.md)",
        data=st.session_state["report"],
        file_name=f"{st.session_state['topic'].replace(' ', '_')}_report.md",
        mime="text/markdown",
    )