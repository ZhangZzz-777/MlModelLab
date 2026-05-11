"""
主程序入口
ML Model Lab - CustomTkinter现代风格版
"""
import logging
import os

log_dir = os.path.join(os.path.dirname(__file__), 'logs')
os.makedirs(log_dir, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(name)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(log_dir, 'app.log'), encoding='utf-8'),
        logging.StreamHandler()
    ]
)

print("正在启动...")

from app import MLTrainingApp

if __name__ == '__main__':
    app = MLTrainingApp()
    app.run()
