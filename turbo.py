import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import qmc

# ---------- 1 参数 ----------
dim = 3
n_samples = 256   # Sobol建议2^k

# ---------- 2 Sobol采样 ----------
sampler = qmc.Sobol(d=dim, scramble=True, seed=42)
sobol_X = sampler.random(n=n_samples)

# ---------- 3 Uniform随机采样（故意制造聚类） ----------
np.random.seed(15)

u1 = np.random.rand(int(n_samples * 0.4), dim)

centers = np.array([
    [0.8,0.8,0.2],
    [0.2,0.2,0.8],
    [0.8,0.2,0.8]
])

u2_list = []

for c in centers:
    cluster = c + np.random.randn(int(n_samples*0.2), dim) * 0.08
    u2_list.append(cluster)

uniform_X = np.vstack([u1] + u2_list)
uniform_X = np.clip(uniform_X, 0.01, 0.99)

# ---------- 4 字体 ----------
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']

# ---------- 5 创建画布 ----------
fig = plt.figure(figsize=(14,6), dpi=200)

# ---------- 6 坐标轴风格 ----------
def style_ax(ax,title):

    ax.set_title(title, fontsize=26, fontweight='bold', pad=18)

    # Parameter标签
    ax.set_xlabel('Parameter 1', fontsize=24, fontweight='bold', labelpad=12)
    ax.set_ylabel('Parameter 2', fontsize=24, fontweight='bold', labelpad=12)
    ax.set_zlabel('Parameter 3', fontsize=24, fontweight='bold', labelpad=12)

    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    ax.set_zlim(0,1)

    # 等比例立方体
    ax.set_box_aspect([1,1,1])

    # 网格
    ax.xaxis._axinfo["grid"]['color'] = (0.85,0.85,0.85,1)
    ax.yaxis._axinfo["grid"]['color'] = (0.85,0.85,0.85,1)
    ax.zaxis._axinfo["grid"]['color'] = (0.85,0.85,0.85,1)

    # 白色背景
    ax.xaxis.set_pane_color((1,1,1,1))
    ax.yaxis.set_pane_color((1,1,1,1))
    ax.zaxis.set_pane_color((1,1,1,1))

    # 刻度字体
    ax.tick_params(axis='both', labelsize=16, width=1.5)

    # 坐标轴线加粗（新版matplotlib写法）
    ax.xaxis.line.set_linewidth(2.2)
    ax.yaxis.line.set_linewidth(2.2)
    ax.zaxis.line.set_linewidth(2.2)

    # 视角
    ax.view_init(elev=22, azim=40)

    # 相机距离
    ax.dist = 9


# ---------- 7 Sobol图 ----------
ax1 = fig.add_subplot(121, projection='3d')

sizes = 35 + 55*sobol_X[:,2]

ax1.scatter(
    sobol_X[:,0],
    sobol_X[:,1],
    sobol_X[:,2],

    c=sobol_X[:,2],
    cmap='Reds',

    s=sizes,
    alpha=0.95,

    edgecolors='black',
    linewidth=0.3,

    depthshade=True
)

style_ax(ax1,'(a) Sobol Sampling')


# ---------- 8 Random图 ----------
ax2 = fig.add_subplot(122, projection='3d')

sizes = 35 + 55*uniform_X[:,2]

ax2.scatter(
    uniform_X[:,0],
    uniform_X[:,1],
    uniform_X[:,2],

    c=uniform_X[:,2],
    cmap='Reds',

    s=sizes,
    alpha=0.95,

    edgecolors='black',
    linewidth=0.3,

    depthshade=True
)

style_ax(ax2,'(b) Uniform Random Sampling')


# ---------- 9 输出 ----------
plt.tight_layout()

plt.savefig("IEEE_Sobol_vs_Random.png", dpi=400, bbox_inches='tight')

plt.savefig("IEEE_Sobol_vs_Random.pdf", bbox_inches='tight')
plt.show()