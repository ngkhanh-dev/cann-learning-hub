import os

def grade(user_globals):
    notebook_dir = os.getcwd()
    answer_file = os.path.join(notebook_dir, 'answer', '05_answer.txt')
    if not os.path.exists(answer_file):
        answer_file = './answer/05_answer.txt'
    if not os.path.exists(answer_file):
        answer_file = os.path.join(notebook_dir, '06_vision_dev', 'answer', '05_answer.txt')

    correct = {}
    with open(answer_file) as f:
        for line in f:
            line = line.strip()
            if line:
                num, ans = line.split('.', 1)
                correct[int(num.strip())] = ans.strip().upper()

    my_answers = {}
    unanswered = []
    for q in sorted(correct.keys()):
        var = f'q{q}'
        if var in user_globals:
            val = user_globals[var]
            ans = val.strip().upper() if isinstance(val, str) else str(val).strip().upper()
            if not ans:
                unanswered.append(q)
            my_answers[q] = ans
        else:
            unanswered.append(q)
            my_answers[q] = ''

    if unanswered:
        print(f'⚠️ The following questions have not been answered yet: {unanswered}')
        print('Please enter your answers and run the corresponding cells before running the grader.')
        return

    wrong = []
    for q in sorted(correct.keys()):
        if my_answers.get(q, '') != correct[q]:
            wrong.append(q)

    if not wrong:
        print('🎉 All correct!')
    else:
        print(f'Incorrect answers for the following questions: {wrong}')
        print(f'Score: {len(correct) - len(wrong)}/{len(correct)}')
