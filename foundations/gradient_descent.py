class Solution:
    def get_minimizer(self, iterations: int, learning_rate: float, init: int) -> float:
        final = init
        for i in range(iterations):
            final -= learning_rate * 2 * final
        return round(final,5)
        