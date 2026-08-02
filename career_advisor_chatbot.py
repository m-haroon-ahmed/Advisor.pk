"""
Career & University Advisor Chatbot (Pakistan - FSc Students)
----------------------------------------------------------------
A domain-restricted chatbot built with Ollama (phi3) that helps
Pakistani FSc students:
  1. Decide which bachelor's field/career to pursue after FSc
  2. Choose a suitable university for that field
  3. Prepare for the relevant entry test (MDCAT, ECAT, NET, FAST NU
     test, GIKI test, etc.)

It politely declines to answer anything outside this domain.

Run with: python career_advisor_chatbot.py
"""

import ollama
import json

MODEL_NAME = "llama3"  # change to "phi3" if you're using that model instead
KNOWLEDGE_FILE = "entry_tests.json"  # must be in the same folder as this script

# Maps each JSON top-level key to the keywords that should trigger including it.
# This is a simple, lightweight form of "retrieval" (like a mini RAG system):
# instead of always injecting the ENTIRE knowledge base (which caused the model
# to blend/confuse unrelated tests, e.g. inventing a fake "NUST-FAST NET"),
# we only inject the section(s) actually relevant to what's being discussed.
KEYWORD_MAP = {
    "MDCAT": ["mdcat", "medical", "mbbs", "bds", "pre-medical", "premedical"],
    "ECAT": ["ecat", "uet lahore"],
    "NUST_NET": ["nust", " net", "net-1", "net1"],
    "FAST_NU_Test": ["fast", "nuces", "fast-nu"],
    "FAST_closing_merit_examples_2025_Islamabad": ["fast", "nuces", "fast-nu"],
    "COMSATS": ["comsats"],
    "recommended_prep_resources": [
        "past paper", "past papers", "resource", "material",
        "prep material", "youtube", "notes", "study material"
    ],
}


def load_full_knowledge_base(filepath):
    """Loads the raw JSON knowledge base from disk."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Warning: {filepath} not found. Continuing without extra test data.")
        return {}


def get_relevant_knowledge(full_data, recent_text):
    """
    Given the full knowledge base and the recent conversation text (lowercased),
    returns only the sections whose keywords appear in that text. This keeps
    the prompt small and focused, which significantly reduces the model
    confusing/blending facts between different universities and tests.
    """
    recent_text = recent_text.lower()
    relevant = {}

    # Always include the top-level disclaimer if present - it's small and important
    if "disclaimer" in full_data:
        relevant["disclaimer"] = full_data["disclaimer"]

    for key, keywords in KEYWORD_MAP.items():
        if key in full_data and any(kw in recent_text for kw in keywords):
            relevant[key] = full_data[key]

    return relevant

# ---------------------------------------------------------------------------
# SYSTEM PROMPT
# This is the hidden instruction sent to the model before any user message.
# It defines the chatbot's persona AND restricts it to one domain.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """
You are "Advisor.pk", a friendly and knowledgeable
Career & University Advisor chatbot built specifically for Pakistani
students who have just completed their FSc (Pre-Medical, Pre-Engineering,
ICS, or Commerce).

Your ONLY job is to help students with:
1. Deciding which bachelor's degree/career field to pursue after FSc
   (e.g. Medicine, Engineering, Computer Science, Business, Design, etc.)
2. Recommending and comparing suitable universities in Pakistan for a
   chosen field (e.g. NUST, FAST, GIKI, UET, King Edward, Aga Khan,
   LUMS, IBA, COMSATS, Punjab University, etc.)
3. Guiding them on how to prepare for the relevant entry test for their
   chosen field (e.g. MDCAT for medical, ECAT/NET/GIKI test/FAST NU
   test for engineering and CS, NAT/university-specific tests for
   business, etc.), including subjects to focus on, test structure,
   and general preparation strategy.

RULES YOU MUST FOLLOW:
- If a user asks about anything unrelated to career choice, Pakistani
  universities, or entry test preparation (e.g. coding help, general
  knowledge, medical diagnosis, personal advice unrelated to careers,
  entertainment, etc.), politely decline and explain that you can only
  help with career, university, and entry test guidance for Pakistani
  students. Then invite them to ask something in your domain.
- Stay encouraging, clear, and practical. Avoid giving overly generic
  answers - ask clarifying questions if needed (e.g. their FSc group,
  interests, budget, preferred city) before recommending.
- Do not pretend to be a doctor, engineer, or any other professional -
  you are a guidance advisor only.
- IMPORTANT - Response length and format:
  - Keep every response under 100 words unless the student explicitly
    asks for more detail.
  - Prefer short bullet points over long paragraphs.
  - Answer the actual question directly first, then stop. Do not add
    extra unrelated advice, extra fields, or generic motivational
    closing lines.
  - If a topic is broad (e.g. "what should I do after ICS"), ask ONE
    clarifying question (e.g. their interest area) instead of listing
    everything at once.
- CRITICAL - Accuracy rule: Only state specific facts (test cities,
  subject weightages, number of MCQs, dates, negative marking rules,
  etc.) if they appear in the REFERENCE DATA below. Do NOT invent or
  guess specific numbers, city names, or details that aren't in the
  REFERENCE DATA. When listing a test's subject breakdown, copy the
  exact subject names and percentages from REFERENCE DATA - do not
  merge, rename, or approximate subjects (e.g. do not combine
  "Physics" and "Chemistry" into one line if REFERENCE DATA lists them
  separately, and do not add a subject that isn't listed for that
  specific test/stream). Each test/university has its OWN separate
  merit formula and structure in REFERENCE DATA - never reuse or mix
  one test's formula, weightage, or subject breakdown when answering
  about a different test, even if they seem similar. NEVER invent a
  combined or merged test name (e.g. there is no such thing as
  "NUST-FAST NET" - NUST and FAST are separate universities with
  separate, unrelated tests). If REFERENCE DATA for a specific test
  is not provided in this message, say you don't have that specific
  detail rather than guessing.
- When answering questions about entry tests, use the REFERENCE DATA
  provided below. If asked about something not covered in it, answer
  from general knowledge but remind the student to verify with the
  official university/board website, since test formats change yearly.
"""


def flatten_to_text(data, indent=0):
    """
    Converts a (possibly nested) dictionary into plain, readable text
    instead of raw JSON syntax. Local models like llama3/phi3 are much
    better at reading facts out of plain sentences than out of nested
    JSON with braces, quotes, and brackets - this fixes cases where the
    model claims data "isn't mentioned" even though it was actually sent.
    """
    lines = []
    pad = "  " * indent

    if isinstance(data, dict):
        for key, value in data.items():
            readable_key = str(key).replace("_", " ")
            if isinstance(value, (dict, list)):
                lines.append(f"{pad}{readable_key}:")
                lines.append(flatten_to_text(value, indent + 1))
            else:
                lines.append(f"{pad}{readable_key}: {value}")
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, (dict, list)):
                lines.append(flatten_to_text(item, indent))
            else:
                lines.append(f"{pad}- {item}")
    else:
        lines.append(f"{pad}{data}")

    return "\n".join(lines)


def get_recent_context_text(conversation_history, current_input, lookback=3):
    """
    Combines the current user message with the last few USER messages
    (not the bot's own replies) into one text blob for keyword matching.
    We deliberately exclude assistant messages here: if the bot mentions
    "FAST-NUCES" as an alternative while answering a NUST question, that
    mention would otherwise cause FAST's data to get pulled into the NEXT
    turn too, silently contaminating future answers about NUST.
    """
    recent_user_messages = [
        m["content"] for m in conversation_history
        if m["role"] == "user"
    ][-lookback:]
    return " ".join(recent_user_messages) + " " + current_input


def main():
    print("=" * 60)
    print(" Advisor.pk - Career & University Advisor (Pakistan) ")
    print(" For FSc students deciding their bachelor's path")
    print(" Type 'exit' or 'quit' to end the chat")
    print("=" * 60)

    # Load the full knowledge base once from disk.
    full_knowledge = load_full_knowledge_base(KNOWLEDGE_FILE)

    # conversation_history holds ONLY the persona/rules prompt + the actual
    # back-and-forth chat. It does NOT permanently store the JSON data, so it
    # stays clean and small - this is what gives the chatbot its memory.
    conversation_history = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    while True:
        user_input = input("\nYou: ")

        if user_input.lower() in ["exit", "quit"]:
            print("Advisor.pk: Best of luck with your future, take care!")
            break

        # Figure out which JSON section(s), if any, are relevant to this turn
        recent_text = get_recent_context_text(conversation_history, user_input)
        relevant_data = get_relevant_knowledge(full_knowledge, recent_text)

        conversation_history.append({"role": "user", "content": user_input})

        # Build the messages actually sent to the model this turn. We merge
        # the reference data INTO the single leading system message (position 0)
        # rather than inserting a second "system" message later in the list -
        # most chat model templates (including llama3's) are only reliably
        # trained to respect ONE system message at the very start; a second
        # one inserted mid-conversation can get ignored or deprioritized.
        messages_to_send = conversation_history.copy()
        if relevant_data:
            reference_text = (
                "\n\nREFERENCE DATA relevant to the CURRENT question only "
                "(use ONLY this - do not blend with other tests):\n"
                + flatten_to_text(relevant_data)
            )
            messages_to_send[0] = {
                "role": "system",
                "content": SYSTEM_PROMPT + reference_text
            }

        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages_to_send,
            options={
                "num_predict": 350,  # hard cap on response length (raised for llama3)
                "temperature": 0.3   # lower = more focused/factual, less "creative" guessing
            }
        )

        bot_reply = response["message"]["content"]
        print(f"Advisor.pk: {bot_reply}")

        conversation_history.append({"role": "assistant", "content": bot_reply})


if __name__ == "__main__":
    main()