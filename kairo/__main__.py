import argparse
import asyncio
import webbrowser


def main() -> None:
    from .cores import go_first

    go_first()
    ask = argparse.ArgumentParser(prog="kairo", description="See what the computer sees when it looks at your hands.")
    ask.add_argument("--window", action="store_true", help="use a plain OpenCV window instead of the browser")
    ask.add_argument("--source", default="0", help="camera number or video file for --window")
    ask.add_argument("--port", type=int, default=7124)
    ask.add_argument("--no-open", action="store_true", help="do not open the browser")
    choice = ask.parse_args()
    if choice.window:
        from .window import run

        return run(int(choice.source) if choice.source.isdigit() else choice.source)
    from .server import run

    def ready(url: str) -> None:
        print(f"Kairo is ready at {url}\nPress Ctrl+C to stop.")
        if not choice.no_open:
            webbrowser.open(url)

    try:
        asyncio.run(run(choice.port, ready))
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
