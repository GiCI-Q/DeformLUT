import os


class Logger:
    def __init__(self, args):
        self.log_path = args.save_folder
        self.no_log = args.no_log

    def write(self, filename, content):
        print(content)
        if not self.no_log:
            os.makedirs(self.log_path, exist_ok=True)
            file_path = os.path.join(self.log_path, f'{filename}.txt')
            with open(file_path, 'a') as f:
                f.write(content + '\n')
