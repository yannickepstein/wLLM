import time

import zmq


def run_request(request: dict, outputs: zmq.Socket) -> None:
    request_id = request["request_id"]
    max_new_tokens = request["max_new_tokens"]
    token_id = request["prompt_token_ids"][-1]

    for step in range(max_new_tokens):
        time.sleep(0.25) # Simulate one model step
        token_id += 1
        outputs.send_json(
            {
                "request_id": request_id,
                "token_id": token_id,
                "finished": step + 1 == max_new_tokens,
            }
        )


def main() -> None:
    with zmq.Context() as context:
        with context.socket(zmq.DEALER) as commands, \
             context.socket(zmq.PUSH) as outputs:
            commands.setsockopt(zmq.IDENTITY, b"engine-0")
            commands.connect("tcp://127.0.0.1:5555")
            outputs.connect("tcp://127.0.0.1:5556")

            commands.send_json({"type": "READY"})

            while True:
                request = commands.recv_json()
                run_request(request, outputs)


if __name__ == "__main__":
    main()
