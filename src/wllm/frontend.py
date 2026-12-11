import asyncio
import json
from contextlib import asynccontextmanager
from uuid import uuid4

import uvicorn
import zmq
import zmq.asyncio
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    prompt_token_ids: list[int] = Field(min_length=1)
    max_new_tokens: int = Field(default=3, ge=1)


async def receive_outputs(output_socket, pending):
    while True:
        output = await output_socket.recv_json()
        queue = pending.get(output["request_id"])
        if queue is not None:
            queue.put_nowait(output)


@asynccontextmanager
async def lifespan(app: FastAPI):
    context = zmq.asyncio.Context()
    requests = context.socket(zmq.ROUTER)
    outputs = context.socket(zmq.PULL)
    receiver = None

    try:
        requests.bind("tcp://127.0.0.1:5555")
        outputs.bind("tcp://127.0.0.1:5556")

        # Wait for an engine ID from a DEALER
        engine_id, payload = await requests.recv_multipart()
        if json.loads(payload) != {"type": "READY"}:
            raise RuntimeError("Expected READY from engine")
        
        pending = {}
        app.state.engine_id = engine_id
        app.state.requests = requests
        app.state.pending = pending
        receiver = asyncio.create_task(receive_outputs(outputs, pending))

        yield
    finally:
        if receiver is not None:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)
        requests.close(linger=0)
        outputs.close(linger=0)
        context.term()


app = FastAPI(lifespan=lifespan)


@app.post("/generate")
async def generate(body: GenerateRequest, request: Request):
    state = request.app.state
    request_id = uuid4().hex

    async def stream():
        queue = asyncio.Queue()
        state.pending[request_id] = queue
        try:
            message = {
                "type": "ADD",
                "request_id": request_id,
                "prompt_token_ids": body.prompt_token_ids,
                "max_new_tokens": body.max_new_tokens,
            }
            await state.requests.send_multipart(
                [state.engine_id, json.dumps(message).encode()]
            )

            while True:
                output = await queue.get()
                yield json.dumps(output) + "\n"
                if output["finished"]:
                    break

        finally:
            state.pending.pop(request_id, None)

    return StreamingResponse(stream(), media_type="application/x-ndjson")


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
