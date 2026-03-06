from abc import ABC, abstractmethod

class IAStrategy(ABC):

    @abstractmethod
    def load_model(self):
        pass

    @abstractmethod
    def process_frame(self, frame):
        pass