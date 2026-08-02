# Advisor.pk 🎓

**Advisor.pk** is a domain-restricted AI chatbot that helps Pakistani FSc students (Pre-Medical, Pre-Engineering, ICS, Commerce) with:

1. **Career guidance** — deciding which bachelor's degree/field to pursue after FSc
2. **University selection** — comparing suitable Pakistani universities for a chosen field (NUST, FAST, GIKI, UET, COMSATS, etc.)
3. **Entry test preparation** — guidance on MDCAT, ECAT, NUST NET, FAST NU Test, and more, including subjects, format, and prep strategy

Built with a locally-run LLM via [Ollama](https://ollama.com/) (llama3/phi3), grounded in a curated JSON knowledge base to keep answers accurate rather than hallucinated.

## Why a knowledge-base file?

Entry test formats in Pakistan change often, and general-purpose LLMs frequently hallucinate specifics (wrong MCQ counts, invented subjects, made-up resources). `entry_tests.json` acts as the chatbot's single source of truth — the bot is instructed to only state facts that appear in this file, and only the section relevant to the current question is injected into the model's context each turn (a lightweight retrieval approach) to prevent it from blending facts between different tests/universities.

## Features

- 🎯 Domain-restricted — politely declines off-topic questions
- 📚 Grounded answers — pulls facts only from `entry_tests.json`, not model memory
- 🔍 Lightweight retrieval — only injects the relevant test/university section per turn, reducing cross-contamination between tests
- 💬 Conversational — remembers chat context within a session
- 🇵🇰 Built specifically for the Pakistani education system (Matric/FSc-based)

## Requirements

- Python 3.9+
- [Ollama](https://ollama.com/) installed and running locally
- A local model pulled via Ollama (e.g. `ollama pull llama3`)

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/advisor-pk.git
cd advisor-pk

# 2. Install dependencies
pip install -r requirements.txt

# 3. Make sure Ollama is running and the model is pulled
ollama pull llama3

# 4. Run the chatbot
python career_advisor_chatbot.py
```

## Usage

```
You: I did ICS, what should I do next?
Advisor.pk: ...

You: I'll do Software Engineering at NUST, how do I prepare for the test?
Advisor.pk: ...

You: exit
```

## Project structure

```
advisor-pk/
├── career_advisor_chatbot.py   # Main chatbot logic (Ollama chat loop, prompt, retrieval)
├── entry_tests.json            # Knowledge base: entry test formats, merit data, prep resources
├── requirements.txt            # Python dependencies
└── README.md
```

## Disclaimer

Entry test patterns and university merit criteria in Pakistan change frequently. `entry_tests.json` is updated periodically but students should always verify details against official university/board websites before relying on them for exam preparation.

## License

MIT
