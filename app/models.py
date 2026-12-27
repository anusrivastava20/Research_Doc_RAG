"""The only file that talks to AI providers, so swapping one means editing one file."""
import re
import time
from functools import lru_cache

import anthropic
import groq
import voyageai

from . import config
from .logs import log, ms_since

RateLimited = voyageai.error.RateLimitError


@lru_cache
def _voyage():
    return voyageai.Client(max_retries=3, timeout=30)


@lru_cache
def _claude():
    return anthropic.Anthropic(timeout=60)


@lru_cache
def _groq():
    return groq.Groq(timeout=60)


def embed(texts, input_type):
    log.debug("sending %d %s text(s) to %s", len(texts), input_type, config.EMBED_MODEL)
    started = time.perf_counter()
    vectors = _voyage().embed(texts, model=config.EMBED_MODEL, input_type=input_type).embeddings
    log.info("%s: %d %s text(s) -> %d vectors in %d ms",
             config.EMBED_MODEL, len(texts), input_type, len(vectors), ms_since(started))
    return vectors


def rerank(question, texts, top_k):
    """Return [(position in texts, relevance score)], best first."""
    log.debug("sending %d candidates to %s", len(texts), config.RERANK_MODEL)
    started = time.perf_counter()
    result = _voyage().rerank(question, texts, model=config.RERANK_MODEL, top_k=top_k)
    log.info("%s: %d candidates -> best %d in %d ms",
             config.RERANK_MODEL, len(texts), len(result.results), ms_since(started))
    return [(r.index, r.relevance_score) for r in result.results]


def generate(system, prompt):
    """Return (text, stop_reason, input_tokens, output_tokens). stop_reason is "end_turn" for a complete reply."""
    provider = _ask_claude if config.ANSWER_MODEL.startswith("claude-") else _ask_groq
    log.debug("system prompt:\n%s", system)
    log.debug("user prompt sent to %s:\n%s", config.ANSWER_MODEL, prompt)
    started = time.perf_counter()
    text, stop, tokens_in, tokens_out = provider(system, prompt)
    log.info("%s: stop=%s, %d tokens in, %d tokens out, %d ms",
             config.ANSWER_MODEL, stop, tokens_in, tokens_out, ms_since(started))
    log.debug("raw reply: %s", text)
    return text, stop, tokens_in, tokens_out


def _ask_claude(system, prompt):
    msg = _claude().messages.create(
        model=config.ANSWER_MODEL,
        max_tokens=2000,
        output_config={"effort": "low"},
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in msg.content if b.type == "text")
    return text, msg.stop_reason, msg.usage.input_tokens, msg.usage.output_tokens


def _plain(text):
    """GPT-OSS cites with lenticular brackets and uses special hyphens and spaces; the app expects [1] and plain text."""
    text = text.replace("\u2011", "-").replace("\u202f", " ").replace("\u00a0", " ")

    def brackets(match):
        numbers = re.findall(r"\d+", re.sub("\u2020[^,]*", "", match[1]))  # drop line references after the dagger
        return "".join(f"[{n}]" for n in numbers) or match[0]
    return re.sub("\u3010([^\u3011]*)\u3011", brackets, text)


def _ask_groq(system, prompt):
    reply = _groq().chat.completions.create(
        model=config.ANSWER_MODEL,
        max_completion_tokens=2000,
        reasoning_effort="low",
        include_reasoning=False,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
    )
    choice = reply.choices[0]
    # Groq says "stop" where Claude says "end_turn"; the rest of the app uses Claude's word.
    stop = "end_turn" if choice.finish_reason == "stop" else choice.finish_reason
    return _plain(choice.message.content or ""), stop, reply.usage.prompt_tokens, reply.usage.completion_tokens
