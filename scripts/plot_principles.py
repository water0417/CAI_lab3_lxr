"""Export report schematics as PNG/SVG; no model execution required."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports' / 'figures'


def diagram(name, labels, subtitle):
    fig, ax = plt.subplots(figsize=(12, 2.7))
    ax.set(xlim=(0, 12), ylim=(0, 2.7))
    ax.axis('off')
    n = len(labels)
    step = 11.7 / n
    width = step - .25
    for i, label in enumerate(labels):
        x = .15 + i * step
        ax.add_patch(FancyBboxPatch((x, 1.0), width, 1.15,
                     boxstyle='round,pad=0.025,rounding_size=0.08',
                     facecolor='#eaf2fa' if i % 2 == 0 else '#eaf6f0',
                     edgecolor='#3c647c', linewidth=1.2))
        ax.text(x + width / 2, 1.575, label, ha='center', va='center', fontsize=10)
        if i < n - 1:
            ax.annotate('', (x + step - .04, 1.575), (x + width + .04, 1.575),
                        arrowprops=dict(arrowstyle='->', color='#3c647c', lw=1.3))
    ax.text(6, .45, subtitle, ha='center', va='center', fontsize=10, color='#354652')
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.99)
    OUT.mkdir(parents=True, exist_ok=True)
    for extension in ['png', 'svg']:
        fig.savefig(OUT / f'{name}.{extension}', dpi=300, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    diagram('classification_pipeline', ['输入图像\n3×32×32', '特征提取\nfθ(x)', '类别得分\n10维 logits', 'Softmax\n类别概率', 'argmax\n预测类别'],
            '训练：类别概率与真实/软标签计算交叉熵，通过反向传播更新参数 θ。')
    diagram('cnn_architecture', ['输入\n3×32×32', '双卷积块①\n64×32×32\n池化→64×16×16', '双卷积块②\n128×16×16\n池化→128×8×8', '双卷积块③\n256×8×8\n池化→256×4×4', '全局平均池化\n256维特征', 'Dropout(0.3)\n全连接256→10'],
            '每个双卷积块包含两次 3×3卷积 + BatchNorm + ReLU；张量维度按“通道×高×宽”表示。')
