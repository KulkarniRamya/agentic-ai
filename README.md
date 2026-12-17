# CrewAI Researcher-Writer-Reviewer

Sequential multi-agent workflow using CrewAI, a local Ollama model and a Streamlit UI.

## Setup
brew install ollama python@3.12
ollama pull llama3.2
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

## Run
streamlit run app.py