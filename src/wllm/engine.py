import zmq

from wllm.model import Model


def run_request(request: dict, outputs: zmq.Socket, model: Model) -> None:
    max_new_tokens = request["max_new_tokens"]
    history = list(request["prompt_token_ids"])
    input_ids = request["prompt_token_ids"]
    cache = None

    for step in range(max_new_tokens):
        token_id, cache = model.next_token(input_ids, cache)
        print(f"input rows: {len(input_ids)}, cached positions: {cache.get_seq_length()}")
        input_ids = [token_id]
        outputs.send_json(
            {
                "request_id": request["request_id"],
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

            model = Model()
            commands.send_json({"type": "READY"})

            while True:
                request = commands.recv_json()
                run_request(request, outputs, model)


if __name__ == "__main__":
    main()
