#!/usr/bin/env python3
"""User-run interactive example using the same validated SDK as the CLI."""
from cannjudge_cli import CANNJudgeClient, print_submission_result


def example_workflow():
    client = CANNJudgeClient()
    if not client.load_session():
        print('Please run in your own terminal first: python3 cannjudge_cli.py login --captcha')
        return
    source = input('Full problem URL or ID: ').strip()
    problem = client.resolve_problem(source)
    print(problem.get('title', ''), problem.get('code_template', 'registry'))
    print(problem.get('desc', ''))
    output = input('Download output directory (please use a new directory): ').strip()
    directory = client.download_package(problem['_id'], output, include_metadata=True)
    print(f'Project downloaded: {directory}')
    print('Complete the editable source files based on the template. For kernel problems, preserve the run_kernel interface and read-only framework.')
    input('Press Enter to continue after completing development and verification: ')
    payload = client.prepare_submission(problem['_id'], directory)
    print('Submission files:', [f['path'] for f in payload.get('files', [])] or 'legacy 4-field project')
    submission_id = client.submit_payload(payload)
    print('Submission ID:', submission_id)
    print_submission_result(client.wait_for_result(submission_id))
    client.save_session()


if __name__ == '__main__':
    example_workflow()
