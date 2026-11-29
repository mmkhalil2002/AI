"""A deterministic output sink for tests and hardware-free deployments."""


class MockBackend:
    kind = "mock"
    online = False

    def __init__(self):
        self.applied = None

    def write(self, position):
        self.applied = dict(position)

    def disable(self):
        self.applied = None
