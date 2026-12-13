#!/usr/bin/env python3
"""Talk to the sglang-omni ASR server from a Mac microphone.

Modes:
  ask   speak a question; the final transcript goes to the LLM and its answer is printed.
  type  speak; each final transcript is pasted into the frontmost window (e.g. a terminal running Claude Code).

Both servers are reached through an SSH tunnel, so the defaults point at localhost:
  ssh -N -L 8000:localhost:8000 -L 8001:localhost:8001 <user>@<server>

Install on the Mac:  pip install sounddevice websockets httpx
"""

import argparse
import asyncio
import base64
import json
import queue
import subprocess
import sys

import httpx
import sounddevice as sd
import websockets

SAMPLE_RATE = 16000  # the realtime endpoint takes mono 16 kHz PCM16 and does not resample
BLOCK_MS = 100


def paste_into_front_window(text: str) -> None:
    # Clipboard + Cmd+V handles Chinese and other non-ASCII text, which `keystroke` does not.
    # The terminal running this script needs Accessibility permission
    # (System Settings → Privacy & Security → Accessibility).
    subprocess.run(["pbcopy"], input=text.encode(), check=True)
    subprocess.run(
        ["osascript", "-e", 'tell application "System Events" to keystroke "v" using command down'],
        check=True,
    )


async def ask_llm(client: httpx.AsyncClient, args, history: list, question: str) -> None:
    history.append({"role": "user", "content": question})
    body = {
        "model": args.llm_model,
        "messages": [{"role": "system", "content": args.system_prompt}] + history,
        "max_tokens": args.max_tokens,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": args.think},
    }
    answer = []
    print("\033[36mQwen:\033[0m ", end="", flush=True)
    async with client.stream("POST", f"{args.llm_url}/chat/completions", json=body, timeout=None) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            delta = json.loads(line[6:])["choices"][0]["delta"]
            piece = delta.get("content") or ""
            answer.append(piece)
            print(piece, end="", flush=True)
    print("\n")
    history.append({"role": "assistant", "content": "".join(answer)})


async def run(args) -> None:
    audio: queue.Queue[bytes] = queue.Queue()

    def on_audio(indata, frames, time_info, status):
        audio.put(bytes(indata))

    session = {
        "decode_interval_ms": args.decode_interval_ms,
        "turn_detection": {
            "type": "server_vad",
            "threshold": 0.5,
            "prefix_padding_ms": 300,
            "silence_duration_ms": args.silence_ms,
        },
    }
    if args.language:
        session["language"] = args.language

    history: list = []
    async with websockets.connect(f"{args.asr_url}/v1/realtime?intent=transcription", max_size=None) as ws, \
            httpx.AsyncClient() as client:
        await ws.send(json.dumps({"type": "session.update", "session": session}))

        async def send_audio():
            loop = asyncio.get_running_loop()
            while True:
                chunk = await loop.run_in_executor(None, audio.get)
                await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                          "audio": base64.b64encode(chunk).decode()}))

        async def receive():
            async for raw in ws:
                event = json.loads(raw)
                kind = event["type"]
                if kind == "error":
                    print(f"\n[server error] {event}", file=sys.stderr)
                elif kind == "transcription.segment":
                    text = event["text"].strip()
                    if not event["is_final"]:
                        # Partials replace each other; redraw the line in place.
                        print(f"\r\033[K\033[90m… {text}\033[0m", end="", flush=True)
                        continue
                    print("\r\033[K", end="")
                    if not text:
                        continue
                    if args.mode == "type":
                        print(f"\033[32m⌨ {text}\033[0m")
                        paste_into_front_window(text + args.suffix)
                    else:
                        print(f"\033[33mYou:\033[0m {text}")
                        await ask_llm(client, args, history, text)

        stream = sd.RawInputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                                   blocksize=SAMPLE_RATE * BLOCK_MS // 1000, callback=on_audio)
        with stream:
            print(f"Listening ({args.mode} mode). Ctrl+C to stop.\n")
            await asyncio.gather(send_audio(), receive())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["ask", "type"])
    p.add_argument("--asr-url", default="ws://localhost:8000")
    p.add_argument("--llm-url", default="http://localhost:8001/v1")
    p.add_argument("--llm-model", default="qwen3.8-27b")
    p.add_argument("--language", default=None, help="e.g. Chinese or English; default auto-detect")
    p.add_argument("--silence-ms", type=int, default=600, help="pause that ends an utterance")
    p.add_argument("--decode-interval-ms", type=int, default=500, help="how often partials refresh")
    p.add_argument("--think", action="store_true", help="let Qwen think before answering (slower)")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--system-prompt", default="You are a helpful assistant. Answer in the user's language, concisely.")
    p.add_argument("--suffix", default=" ", help="appended after each pasted utterance in type mode")
    args = p.parse_args()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
