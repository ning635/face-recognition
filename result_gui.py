import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import os

# 结果数据
DATASET_RESULTS = {
    'AR': 98.40,
    'Feret': 66.85,
    'Video': 98.33
}
FERET_METHODS = [
    ('无预处理(基线)', 66.85, '-'),
    ('直方图均衡化', 70.92, '+4.08%'),
    ('CLAHE', 66.30, '-0.55%'),
    ('Gamma校正', 61.41, '-5.44%')
]
MATRIX_PATHS = {
    'AR': 'results/ar/2_混淆矩阵_PCA_SVM.png',
    'Feret': 'results/feret/2_混淆矩阵_PCA_SVM.png',
    'Video': 'results/video/2_混淆矩阵_PCA_SVM.png'
}

class ResultGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('人脸识别实验结果展示')
        self.geometry('520x480')
        self.resizable(False, False)
        self.configure(bg='#f7f7f7')
        self.create_widgets()

    def create_widgets(self):
        title = tk.Label(self, text='人脸识别实验结果展示', font=('Microsoft YaHei', 18, 'bold'), bg='#f7f7f7')
        title.pack(pady=10)

        # 数据集选择
        frame_top = tk.Frame(self, bg='#f7f7f7')
        frame_top.pack(pady=5)
        tk.Label(frame_top, text='选择数据集：', font=('Microsoft YaHei', 12), bg='#f7f7f7').pack(side='left')
        self.dataset_var = tk.StringVar(value='AR')
        dataset_menu = ttk.Combobox(frame_top, textvariable=self.dataset_var, values=list(DATASET_RESULTS.keys()), state='readonly', width=8)
        dataset_menu.pack(side='left')
        dataset_menu.bind('<<ComboboxSelected>>', self.update_content)

        # 结果展示区
        self.result_frame = tk.Frame(self, bg='#f7f7f7')
        self.result_frame.pack(pady=10, fill='x')
        self.method_table = None
        self.img_label = None
        self.update_content()

        # 退出按钮
        tk.Button(self, text='退出', font=('Microsoft YaHei', 12), width=10, command=self.destroy).pack(pady=10)

    def update_content(self, event=None):
        for widget in self.result_frame.winfo_children():
            widget.destroy()
        ds = self.dataset_var.get()
        # 展示准确率
        tk.Label(self.result_frame, text=f'{ds} 数据集结果', font=('Microsoft YaHei', 14, 'bold'), bg='#f7f7f7').pack(pady=2)
        acc = DATASET_RESULTS[ds]
        tk.Label(self.result_frame, text=f'PCA+SVM (无预处理) 准确率：{acc:.2f}%', font=('Microsoft YaHei', 12), bg='#f7f7f7').pack(pady=2)
        # 展示预处理方法对比（仅Feret）
        if ds == 'Feret':
            tk.Label(self.result_frame, text='预处理方法对比', font=('Microsoft YaHei', 12, 'bold'), bg='#f7f7f7').pack(pady=4)
            self.method_table = ttk.Treeview(self.result_frame, columns=('m', 'a', 'd'), show='headings', height=4)
            self.method_table.heading('m', text='方法')
            self.method_table.heading('a', text='准确率')
            self.method_table.heading('d', text='提升')
            for m, a, d in FERET_METHODS:
                self.method_table.insert('', 'end', values=(m, f'{a:.2f}%', d))
            self.method_table.pack(pady=2)
        # 展示混淆矩阵
        tk.Label(self.result_frame, text='混淆矩阵可视化', font=('Microsoft YaHei', 12, 'bold'), bg='#f7f7f7').pack(pady=4)
        img_path = MATRIX_PATHS.get(ds)
        self.img_label = tk.Label(self.result_frame, bg='#f7f7f7')
        self.img_label.pack()
        if img_path and os.path.exists(img_path):
            from PIL import Image, ImageTk
            img = Image.open(img_path)
            img = img.resize((260, 220))
            self.tk_img = ImageTk.PhotoImage(img)
            self.img_label.config(image=self.tk_img, text='')
        else:
            self.img_label.config(image='', text='图片未找到', font=('Microsoft YaHei', 12), fg='red')

if __name__ == '__main__':
    app = ResultGUI()
    app.mainloop()
