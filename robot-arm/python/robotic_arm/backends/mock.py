"""A deterministic output sink for tests and hardware-free deployments."""


class MockBackend:
    kind = "mock"
    online = False

    def __init__(self):
        """Initialize the mock backend with no applied targets."""
        self.applied = None

    def write(self, position):
        """Store a snapshot of the commanded wire targets for inspection."""
        self.applied = dict(position)

    def disable(self):
        """Clear the applied targets to represent disabled outputs."""
        self.applied = None
