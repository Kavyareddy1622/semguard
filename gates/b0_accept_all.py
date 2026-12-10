from interfaces import Gate, Decision


class B0AcceptAll(Gate):
    name = "B0"

    def decide(self, repair, drifted_df, history):
        return Decision("accept", "no verification")
