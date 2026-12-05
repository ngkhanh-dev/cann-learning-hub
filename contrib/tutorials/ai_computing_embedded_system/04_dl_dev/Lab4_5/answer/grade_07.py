"""
grade_07.py - Lab 4.5 Post-Lab Exercise Grader
Lab 4.5 Deep Learning Network Deployment on Ascend Orange Pi
"""


def grade(g):
    """Grade the 10 post-lab exercise questions for Lab 4.5."""
    answers = {
        'q1':  'C',
        'q2':  'B',
        'q3':  'B',
        'q4':  'B',
        'q5':  'B',
        'q6':  'B',
        'q7':  'C',
        'q8':  'B',
        'q9':  'B',
        'q10': 'B',
    }

    score = 0
    total = len(answers)

    print("=" * 50)
    print("         Lab 4.5 Grading Results")
    print("=" * 50)

    for qid, correct_ans in answers.items():
        student_ans = g.get(qid, '').strip().upper()
        if student_ans == correct_ans:
            print(f"  {qid}: {student_ans}  Correct")
            score += 1
        elif student_ans:
            print(f"  {qid}: {student_ans}  Incorrect (Correct answer: {correct_ans})")
        else:
            print(f"  {qid}: Unanswered (Correct answer: {correct_ans})")

    print("=" * 50)
    print(f"  Score: {score}/{total}  ({score/total*100:.0f}%)")
    if score == total:
        print("  All correct! Congratulations on mastering the complete deep learning deployment workflow on Ascend Orange Pi!")
    elif score >= total * 0.6:
        print("  Passed. Review the topics related to any missed questions.")
    else:
        print("  Did not pass. Please review the lab materials and try again.")
    print("=" * 50)
