import zmq

from collections import deque
from dataclasses import dataclass

from transformers.cache_utils import Cache
from wllm.model import Model


MAX_ACTIVE = 4


@dataclass
class ActiveRequest:
    request_id: str
    input_ids: list[int]
    remaining_tokens: int
    cache: Cache | None = None


def admit(message: dict) -> ActiveRequest:
    return ActiveRequest(
        request_id=message["request_id"],
        input_ids=message["prompt_token_ids"],
        remaining_tokens=message["max_new_tokens"],
    )


def run_engine(commands: zmq.Socket, outputs: zmq.Socket, model: Model) -> None:
    active: deque[ActiveRequest] = deque()

    while True:
        if not active:
            # Nothing to compute. Sleep until the first request arrives.
            active.append(admit(commands.recv_json()))
        elif len(active) < MAX_ACTIVE and commands.poll(timeout=0):
            # Work is already available. Admit one newcomer without waiting.
            active.append(admit(commands.recv_json()))

        req = active.popleft()
        token_id, req.cache = model.next_token(req.input_ids, req.cache)
        req.remaining_tokens -= 1
        finished = req.remaining_tokens == 0

        outputs.send_json({
            "request_id": req.request_id,
            "token_id": token_id,
            "finished": finished,
        })

        if not finished:
            req.input_ids = [token_id]
            active.append(req)


def main() -> None:
    with zmq.Context() as context:
        with context.socket(zmq.DEALER) as commands, \
             context.socket(zmq.PUSH) as outputs:
            commands.setsockopt(zmq.IDENTITY, b"engine-0")
            commands.connect("tcp://127.0.0.1:5555")
            outputs.connect("tcp://127.0.0.1:5556")

            model = Model()
            commands.send_json({"type": "READY"})
            
            run_engine(commands, outputs, model)

if __name__ == "__main__":
    main()
