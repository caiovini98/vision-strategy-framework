class DetectionContext:

    def __init__(self, strategy):
        self.strategy = strategy
        self.strategy.load_model()

    def execute(self, frame):
        return self.strategy.process_frame(frame)