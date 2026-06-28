import math

AI = "X"
PLAYER = "O"
BLANK = "_"


def print_board(grid):
    print()

    for row in grid:
        print(" ".join(row))

    print()


def board_full(grid):
    for row in grid:
        if BLANK in row:
            return False
    return True


def winner_after_move(grid, row, col):


    symbol = grid[row][col]

    if symbol == BLANK:
        return 0

    # Row check
    if all(grid[row][c] == symbol for c in range(3)):
        return 10 if symbol == AI else -10

    # Column check
    if all(grid[r][col] == symbol for r in range(3)):
        return 10 if symbol == AI else -10

    # Main diagonal
    if row == col:
        if all(grid[i][i] == symbol for i in range(3)):
            return 10 if symbol == AI else -10

    # Secondary diagonal
    if row + col == 2:
        if all(grid[i][2 - i] == symbol for i in range(3)):
            return 10 if symbol == AI else -10

    return 0


def minimax(grid, depth, maximizing, last_row, last_col):

    result = winner_after_move(
        grid,
        last_row,
        last_col
    )

    if result == 10:
        return result - depth

    if result == -10:
        return result + depth

    if board_full(grid):
        return 0

    if maximizing:

        value = -math.inf

        for r in range(3):
            for c in range(3):

                if grid[r][c] != BLANK:
                    continue

                grid[r][c] = AI

                score = minimax(
                    grid,
                    depth + 1,
                    False,
                    r,
                    c
                )

                grid[r][c] = BLANK

                value = max(value, score)

        return value

    else:

        value = math.inf

        for r in range(3):
            for c in range(3):

                if grid[r][c] != BLANK:
                    continue

                grid[r][c] = PLAYER

                score = minimax(
                    grid,
                    depth + 1,
                    True,
                    r,
                    c
                )

                grid[r][c] = BLANK

                value = min(value, score)

        return value


def ai_move(grid):

    best_value = -math.inf
    best_position = None

    for r in range(3):
        for c in range(3):

            if grid[r][c] != BLANK:
                continue

            grid[r][c] = AI

            value = minimax(
                grid,
                0,
                False,
                r,
                c
            )

            grid[r][c] = BLANK

            if value > best_value:
                best_value = value
                best_position = (r, c)

    return best_position


def main():

    board = [[BLANK] * 3 for _ in range(3)]

    print("Tic Tac Toe")
    print("Player =", PLAYER)
    print("Computer =", AI)

    print_board(board)

    while True:

        try:
            row = int(input("Row (0-2): "))
            col = int(input("Column (0-2): "))

        except ValueError:
            print("Invalid input.")
            continue

        if row not in range(3) or col not in range(3):
            print("Position outside board.")
            continue

        if board[row][col] != BLANK:
            print("Cell already occupied.")
            continue

        board[row][col] = PLAYER

        print_board(board)

        if winner_after_move(board, row, col) == -10:
            print("You win!")
            break

        if board_full(board):
            print("Draw!")
            break

        print("Computer thinking...")

        move = ai_move(board)

        if move is None:
            print("Draw!")
            break

        ai_row, ai_col = move

        board[ai_row][ai_col] = AI

        print(
            f"Computer played "
            f"({ai_row}, {ai_col})"
        )

        print_board(board)

        if winner_after_move(
            board,
            ai_row,
            ai_col
        ) == 10:
            print("Computer wins!")
            break

        if board_full(board):
            print("Draw!")
            break


if __name__ == "__main__":
    main()