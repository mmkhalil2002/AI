# Verification

The full suite passed on Windows with Python 3.12, with 14 automated tests. The Windows build compiled PyBullet 3.2.7 from source.

- [Client and simulator verification](VERIFICATION_CLIENT.md)
- [Server verification](VERIFICATION_SERVER.md)
- [Shared library verification](VERIFICATION_LIBRARY.md)

Run the full suite with `python -m unittest discover -s tests -v` from the project root after installing the client requirements. For headless server verification, install the server requirements and run `python -m unittest discover -s tests -p test_server.py -v`.
