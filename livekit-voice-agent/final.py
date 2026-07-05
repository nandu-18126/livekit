import asyncio
import json
import os
import time

import sounddevice as sd
import websockets
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("SMALLEST_API_KEY")

SAMPLE_RATE = 16000
CHUNK_SIZE = 2048

speech_start_time = None
first_partial_received = False


async def stream_mic():

    global speech_start_time
    global first_partial_received

    url = (
        "wss://api.smallest.ai/waves/v1/pulse/get_text"
        "?language=en"
        "&encoding=linear16"
        "&sample_rate=16000"
        "&word_timestamps=true"
    )

    headers = {
        "Authorization": f"Bearer {API_KEY}"
    }

    async with websockets.connect(
        url,
        additional_headers=headers,
    ) as ws:

        print(
            "\nConnected to SmallestAI Pulse STT",
            flush=True,
        )

        # ---------------- RECEIVE TRANSCRIPTS ----------------
        async def receive():

            global speech_start_time
            global first_partial_received

            while True:

                try:

                    message = await ws.recv()

                    data = json.loads(message)

                    transcript = data.get(
                        "transcript",
                        "",
                    )

                    is_final = data.get(
                        "is_final",
                        False,
                    )

                    # ---------------- FIRST PARTIAL ----------------
                    if (
                        transcript
                        and not is_final
                        and not first_partial_received
                    ):

                        if speech_start_time is not None:

                            ttft = (
                                time.time()
                                - speech_start_time
                            ) * 1000

                            print(
                                "\n========== REAL STT TTFT ==========",
                                flush=True,
                            )

                            print(
                                f"TTFT: {ttft:.0f} ms",
                                flush=True,
                            )

                            print(
                                f"Partial transcript: "
                                f"{transcript}",
                                flush=True,
                            )

                            first_partial_received = True

                    # ---------------- FINAL TRANSCRIPT ----------------
                    if transcript and is_final:

                        print(
                            "\n========== FINAL TRANSCRIPT ==========",
                            flush=True,
                        )

                        print(
                            transcript,
                            flush=True,
                        )

                        speech_start_time = None
                        first_partial_received = False

                except Exception as e:

                    print(
                        f"\nReceive error: {e}",
                        flush=True,
                    )

        # ---------------- SEND AUDIO ----------------
        async def send_audio():

            global speech_start_time

            loop = asyncio.get_event_loop()

            def callback(
                indata,
                frames,
                time_info,
                status,
            ):

                global speech_start_time

                try:

                    # first detected speech chunk
                    if speech_start_time is None:

                        speech_start_time = time.time()

                        print(
                            "\n========== USER STARTED SPEAKING ==========",
                            flush=True,
                        )

                    audio_bytes = bytes(indata)

                    asyncio.run_coroutine_threadsafe(
                        ws.send(audio_bytes),
                        loop,
                    )

                except Exception as e:

                    print(
                        f"\nAudio callback error: {e}",
                        flush=True,
                    )

            with sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                blocksize=CHUNK_SIZE,
                dtype="int16",
                channels=1,
                callback=callback,
            ):

                print(
                    "\nListening...",
                    flush=True,
                )

                while True:
                    await asyncio.sleep(0.1)

        await asyncio.gather(
            receive(),
            send_audio(),
        )


if __name__ == "__main__":

    try:

        asyncio.run(stream_mic())

    except KeyboardInterrupt:

        print(
            "\nStopped.",
            flush=True,
        )