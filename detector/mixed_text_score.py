WINDOW_SIZE = 3
WINDOW_WEIGHT = 0.5


def strongest_window(scores: list[float]) -> float:
    if not scores:
        return 0.0

    width = min(WINDOW_SIZE, len(scores))
    return max(
        sum(scores[start:start + width]) / width
        for start in range(len(scores) - width + 1)
    )


def combine_scores(document_score: float, sentence_scores: list[float]) -> float:
    window_score = strongest_window(sentence_scores)
    return (1 - WINDOW_WEIGHT) * document_score + WINDOW_WEIGHT * window_score
