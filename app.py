"""AI 20 Questions — play 20 Questions against Groq-powered AI in two modes."""

import json
import random

import streamlit as st
from groq import Groq

# Page config must be the first Streamlit call in the script.
st.set_page_config(page_title="AI 20 Questions", page_icon="🎯", layout="centered")


# ---------------------------------------------------------------------------
# Groq client setup
# ---------------------------------------------------------------------------
def get_groq_client():
    """Build a Groq client from Streamlit secrets.

    Returns a Groq instance on success, or None when the key is unavailable.
    The key is never hardcoded, read from the environment, or shown in the UI.
    """
    try:
        key = st.secrets["GROQ_API_KEY"]
        return Groq(api_key=key)
    except FileNotFoundError:
        st.sidebar.error(
            "Secrets file not found. Create .streamlit/secrets.toml for local development."
        )
    except KeyError:
        st.sidebar.warning(
            "GROQ_API_KEY not found in secrets. Game is disabled."
        )
    except Exception as e:
        st.sidebar.error(f"Error loading API key: {e}")
    return None


# ---------------------------------------------------------------------------
# Groq call helper
# ---------------------------------------------------------------------------
# Default Groq model (free-tier friendly). Change if you want a different model.
GROQ_MODEL = "openai/gpt-oss-20b"


def call_groq(client, messages, temperature=0.3, max_tokens=300):
    """Call the Groq chat completions API and return the trimmed text.

    On failure, shows a Streamlit error and returns None (never crashes the app).
    """
    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        message = response.choices[0].message
        content = getattr(message, "content", None)
        if content and content.strip():
            return content.strip()

        # Some models may place text in a reasoning field; use it as a fallback.
        reasoning = getattr(message, "reasoning", None) or getattr(
            message, "reasoning_content", None
        )
        if reasoning and isinstance(reasoning, str) and reasoning.strip():
            # Take the last non-empty line as a best-effort answer.
            lines = [ln.strip() for ln in reasoning.strip().splitlines() if ln.strip()]
            if lines:
                return lines[-1]
        return None
    except Exception as e:
        st.error(f"Groq API call failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Game logic helpers
# ---------------------------------------------------------------------------
def _format_history(history):
    """Format Q&A history as 'Q1: ... → A1: ...' lines."""
    lines = []
    for i, item in enumerate(history, start=1):
        lines.append(f"Q{i}: {item['question']} → A{i}: {item['answer']}")
    return "\n".join(lines)


def _strip_question_prefix(text):
    """Remove leading numbering like '1.' or 'Q1:' from a question string."""
    if not text:
        return text
    t = text.strip()
    # Strip patterns like "Q1:", "Q1.", "1.", "1:", "1)"
    import re

    t = re.sub(r"^(?:Q\s*\d+\s*[:.)-]\s*|\d+\s*[:.)-]\s*)", "", t, flags=re.IGNORECASE)
    return t.strip()


def get_next_question(client, history):
    """Ask the AI for the next strategic yes/no question based on history."""
    system_msg = (
        "You are playing 20 Questions. The user is thinking of a secret object. "
        "Your job is to ask a single yes/no question to narrow down what it is. "
        "Use the history of previous questions and answers. Ask strategic questions "
        "that split the possibility space roughly in half. Output ONLY the question "
        "text, nothing else. Do not number the question. Do not add explanations. "
        "The question must be answerable with Yes, No, or Sometimes."
    )
    if not history:
        user_msg = "Ask your first question."
    else:
        user_msg = _format_history(history) + "\n\nAsk your next question."

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    raw = call_groq(client, messages, temperature=0.7, max_tokens=100)
    if raw is None:
        return None
    return _strip_question_prefix(raw)


def make_final_guess(client, history):
    """Ask the AI to make its single best guess after 20 questions."""
    system_msg = (
        "You are playing 20 Questions. You have run out of questions. "
        "Based on the history of yes/no answers, make your single best guess "
        "at what the object is. Output ONLY the guess as a short noun phrase "
        "(e.g., 'a bicycle', 'an apple'). Do not add explanations."
    )
    user_msg = _format_history(history) if history else "No questions were asked."
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    return call_groq(client, messages, temperature=0.3, max_tokens=50)


def answer_user_question(client, ai_secret, question):
    """Answer the user's yes/no question truthfully about the AI's secret object."""
    system_msg = (
        f"You are secretly thinking of this object: {ai_secret}. "
        "The user will ask you yes/no questions to guess it. Answer each question "
        "truthfully based on the object. Output ONLY one word: 'Yes', 'No', or "
        "'Sometimes'. Do not add punctuation or explanations."
    )
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": question},
    ]
    raw = call_groq(client, messages, temperature=0.1, max_tokens=10)
    if raw is None:
        return None
    # Normalize: take the first word and match against allowed answers.
    cleaned = raw.strip().lower().rstrip(".!?,")
    if cleaned == "yes":
        return "Yes"
    if cleaned == "no":
        return "No"
    if cleaned == "sometimes":
        return "Sometimes"
    # If the model returned extra text, try to find a known token.
    for token, label in [("yes", "Yes"), ("no", "No"), ("sometimes", "Sometimes")]:
        if token in cleaned.split():
            return label
    return "Sometimes"


def pick_ai_secret(client):
    """Pick a random common object for the AI to think of."""
    system_msg = (
        "Output ONLY a single common everyday object as a short noun phrase "
        "(e.g., 'a bicycle', 'an apple', 'a toothbrush'). Do not add punctuation, "
        "explanations, or articles beyond 'a' or 'an'."
    )
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": "Pick a random common object."},
    ]
    result = call_groq(client, messages, temperature=1.0, max_tokens=20)
    if result:
        # Strip stray quotes/punctuation
        result = result.strip().strip('"').strip("'").strip(".")
        if result:
            return result
    return random.choice(
        [
            "a bicycle",
            "an apple",
            "a toothbrush",
            "a laptop",
            "a coffee mug",
            "a pair of scissors",
            "a book",
            "a chair",
        ]
    )


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
def init_session_state():
    """Initialize all game state keys if they don't exist yet."""
    defaults = {
        "history": [],
        "questions_asked": 0,
        "game_over": False,
        "ai_final_guess": None,
        "ai_secret": None,
        "user_questions": [],
        "user_guess": "",
        "pending_question": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_game():
    """Clear all game-related session state and rerun."""
    for key in [
        "history",
        "questions_asked",
        "game_over",
        "ai_final_guess",
        "ai_secret",
        "user_questions",
        "user_guess",
        "pending_question",
        "ai_won",
        "_pending_user_question",
        "user_q_input",
        "user_guess_input",
    ]:
        if key in st.session_state:
            del st.session_state[key]
    st.rerun()


# ---------------------------------------------------------------------------
# Mode 1: AI guesses the user's object
# ---------------------------------------------------------------------------
def render_ai_guesses_mode(client):
    """Render the mode where the AI asks questions to guess the user's object."""
    st.header("🤖 The AI is trying to guess your object")
    st.write(f"Question {st.session_state.questions_asked + 1} of 20")
    st.progress(min(st.session_state.questions_asked / 20, 1.0))

    # If the game is over, show the final result.
    if st.session_state.game_over:
        if st.session_state.ai_final_guess is not None:
            st.subheader(f"🎯 My final guess: {st.session_state.ai_final_guess}")

            # Only show win/lose buttons if the AI actually made a guess (not a give-up).
            if st.session_state.ai_final_guess != "I give up — you stumped me!":
                st.write("Did I get it right?")
                col_yes, col_no = st.columns(2)
                with col_yes:
                    if st.button("✅ Yes, you got it!", use_container_width=True):
                        st.session_state["ai_won"] = True
                with col_no:
                    if st.button("❌ No, I win!", use_container_width=True):
                        st.session_state["ai_won"] = False

                if st.session_state.get("ai_won") is True:
                    st.balloons()
                    st.success("The AI wins! 🎉")
                elif st.session_state.get("ai_won") is False:
                    st.error("You win! The AI couldn't guess your object. 🏆")
            else:
                st.info("You stumped the AI this time. Start a new game to play again!")

        with st.expander("📜 Full Question History", expanded=True):
            if not st.session_state.history:
                st.write("No questions were asked.")
            else:
                for i, item in enumerate(st.session_state.history, start=1):
                    st.markdown(f"**Q{i}:** {item['question']}  \n**A{i}:** {item['answer']}")
        return

    # Generate the next question if we don't have one pending.
    if st.session_state.pending_question is None:
        with st.spinner("The AI is thinking..."):
            q = get_next_question(client, st.session_state.history)
        if not q:
            st.error("The AI did not return a question. Please try **New Game** (or check the model/API).")
            return
        st.session_state.pending_question = q

    st.info(f"**{st.session_state.pending_question}**")

    col_yes, col_no, col_maybe = st.columns(3)
    answer = None
    with col_yes:
        if st.button("✅ Yes", use_container_width=True):
            answer = "Yes"
    with col_no:
        if st.button("❌ No", use_container_width=True):
            answer = "No"
    with col_maybe:
        if st.button("🤔 Sometimes", use_container_width=True):
            answer = "Sometimes"

    if answer is not None:
        st.session_state.history.append(
            {"question": st.session_state.pending_question, "answer": answer}
        )
        st.session_state.questions_asked += 1
        st.session_state.pending_question = None

        if st.session_state.questions_asked >= 20:
            with st.spinner("Making final guess..."):
                guess = make_final_guess(client, st.session_state.history)
            st.session_state.ai_final_guess = (
                guess if guess else "I'm not sure what it is."
            )
            st.session_state.game_over = True
        st.rerun()

    # History of previous questions.
    with st.expander("📜 Previous Questions"):
        if not st.session_state.history:
            st.write("No questions yet.")
        else:
            for i, item in enumerate(st.session_state.history, start=1):
                st.markdown(f"**Q{i}:** {item['question']}  \n**A{i}:** {item['answer']}")

    # Give-up option.
    st.divider()
    if st.button("🔍 Give up — reveal answer"):
        st.session_state.game_over = True
        st.session_state.ai_final_guess = "I give up — you stumped me!"
        st.rerun()


# ---------------------------------------------------------------------------
# Mode 2: User guesses the AI's secret object
# ---------------------------------------------------------------------------
def render_user_guesses_mode(client):
    """Render the mode where the user asks questions to guess the AI's object."""
    if st.session_state.ai_secret is None:
        with st.spinner("Picking a secret object..."):
            st.session_state.ai_secret = pick_ai_secret(client)

    st.header("🧠 The AI is thinking of an object — can you guess it?")
    st.caption("Ask yes/no questions to narrow it down. You have 20 questions.")

    asked = len(st.session_state.user_questions)
    st.write(f"Questions asked: {asked} of 20")
    st.progress(min(asked / 20, 1.0))

    # Question input (disabled once 20 questions are used).
    if asked >= 20:
        st.warning("You've used all 20 questions!")

    st.text_input(
        "Your question",
        key="user_q_input",
        placeholder="e.g., Is it alive?",
        disabled=(asked >= 20),
    )

    def _handle_ask():
        """Callback: process the user's question, then clear the input."""
        question = (st.session_state.get("user_q_input") or "").strip()
        if not question or len(st.session_state.user_questions) >= 20:
            return
        # Store the question to process after the callback (API call happens below).
        st.session_state["_pending_user_question"] = question
        st.session_state["user_q_input"] = ""

    ask_clicked = st.button("Ask Question", disabled=(asked >= 20), on_click=_handle_ask)

    # Process a pending user question (set by the callback).
    pending = st.session_state.pop("_pending_user_question", None)
    if pending:
        with st.spinner("Thinking..."):
            answer = answer_user_question(client, st.session_state.ai_secret, pending)
        if answer is not None:
            st.session_state.user_questions.append(
                {"question": pending, "answer": answer}
            )
            st.rerun()
        # If answer is None, call_groq already showed an error; don't rerun.

    # History of Q&A.
    with st.expander("📜 Your Questions", expanded=True):
        if not st.session_state.user_questions:
            st.write("No questions asked yet.")
        else:
            for i, item in enumerate(st.session_state.user_questions, start=1):
                st.markdown(f"**Q{i}:** {item['question']}  \n**A{i}:** {item['answer']}")

    st.divider()

    # Guess section (always visible).
    st.subheader("Make a guess")
    guess_value = st.text_input(
        "Your final guess",
        key="user_guess_input",
        placeholder="e.g., a bicycle",
    )
    if st.button("🎯 Submit Guess"):
        guess = (guess_value or "").strip()
        if not guess:
            st.warning("Type a guess first.")
        else:
            system_msg = (
                f"You are checking a guess in 20 Questions. The secret object is "
                f"'{st.session_state.ai_secret}'. The user guessed '{guess}'. "
                "Output ONLY 'correct' if the guess is the same object or a very "
                "close synonym, otherwise output 'wrong'. Be lenient with synonyms "
                "(e.g., 'bike' vs 'bicycle')."
            )
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": guess},
            ]
            with st.spinner("Checking your guess..."):
                verdict = call_groq(client, messages, temperature=0.0, max_tokens=10)
            if verdict is None:
                # Error already shown by call_groq.
                pass
            elif "correct" in verdict.lower():
                st.balloons()
                st.success(
                    f"🎉 Correct! The object was {st.session_state.ai_secret}."
                )
            else:
                st.error("❌ Not quite. Keep guessing or ask more questions!")

    # Reveal button.
    if st.button("🔍 Reveal Answer"):
        st.info(f"The object was: **{st.session_state.ai_secret}**")


# ---------------------------------------------------------------------------
# Sidebar and main app
# ---------------------------------------------------------------------------
def main():
    """App entry point: sidebar, mode selection, and game rendering."""
    st.sidebar.title("🎯 AI 20 Questions")
    st.sidebar.caption(
        "Think of an object. The AI will try to guess it in 20 yes/no questions. "
        "Or flip the roles and read the AI's mind!"
    )
    st.sidebar.divider()

    client = get_groq_client()
    if client is not None:
        st.sidebar.success("Groq API connected")
    else:
        st.sidebar.error("Groq API not configured — game cannot run.")
        st.stop()

    mode = st.sidebar.radio(
        "Game Mode",
        ["🤖 AI Guesses (You Think)", "🧠 You Guess (AI Thinks)"],
        key="game_mode",
    )
    st.sidebar.divider()

    if st.sidebar.button("🔄 New Game", use_container_width=True):
        reset_game()

    init_session_state()

    # Render the selected mode.
    if mode == "🤖 AI Guesses (You Think)":
        render_ai_guesses_mode(client)
    else:
        render_user_guesses_mode(client)


if __name__ == "__main__":
    main()
