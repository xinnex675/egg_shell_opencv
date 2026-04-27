from __future__ import annotations

from pathlib import Path
from typing import Iterable

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from PIL import Image, ImageDraw, ImageFont


ROOT = Path("/home/xin/code/eggshell_opencv")
OUT_DOCX = ROOT / "TECHNICAL_OVERVIEW.docx"
OUT_IMG_DIR = ROOT / "outputs" / "docs"
PIPELINE_IMG = OUT_IMG_DIR / "system_pipeline.png"
TRAIN_PIPELINE_IMG = OUT_IMG_DIR / "training_pipeline.png"


def set_font(run_or_style, name: str = "Microsoft YaHei", size: int | None = None, bold: bool | None = None):
    font = getattr(run_or_style, "font", None)
    if font is not None:
        font.name = name
        if size is not None:
            font.size = Pt(size)
        if bold is not None:
            font.bold = bold

    element = getattr(run_or_style, "_element", None)
    if element is None:
        element = getattr(run_or_style, "element", None)
    if element is not None:
        rpr = getattr(element, "rPr", None)
        if rpr is None and hasattr(element, "get_or_add_rPr"):
            rpr = element.get_or_add_rPr()
        if rpr is not None and hasattr(rpr, "rFonts"):
            rpr.rFonts.set(qn("w:eastAsia"), name)


def set_cell_text(cell, text: str, *, bold: bool = False, size: int = 10):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    set_font(run, size=size, bold=bold)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_paragraph(doc: Document, text: str, *, size: int = 11, bold: bool = False,
                  align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after: int = 6, first_line_cm: float | None = 0.74):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.35
    if first_line_cm is not None:
        p.paragraph_format.first_line_indent = Cm(first_line_cm)
    run = p.add_run(text)
    set_font(run, size=size, bold=bold)
    return p


def add_bullet(doc: Document, text: str, *, size: int = 11):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(text)
    set_font(run, size=size)
    return p


def add_number(doc: Document, text: str, *, size: int = 11):
    p = doc.add_paragraph(style="List Number")
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(text)
    set_font(run, size=size)
    return p


def add_heading(doc: Document, text: str, level: int):
    h = doc.add_heading(level=level)
    h.paragraph_format.space_after = Pt(4)
    run = h.add_run(text)
    set_font(run, size={1: 16, 2: 13, 3: 11}.get(level, 11), bold=True)
    return h


def iter_font_candidates() -> Iterable[Path]:
    yield Path("/mnt/c/Windows/Fonts/msyh.ttc")
    yield Path("/mnt/c/Windows/Fonts/msyhbd.ttc")
    yield Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    yield Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")
    yield Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


def load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = list(iter_font_candidates())
    if bold:
        candidates = [Path("/mnt/c/Windows/Fonts/msyhbd.ttc")] + candidates
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_box(draw: ImageDraw.ImageDraw, xy, title: str, desc: str,
             *, fill: str, outline: str, title_font, body_font):
    x1, y1, x2, y2 = xy
    draw.rounded_rectangle(xy, radius=20, fill=fill, outline=outline, width=3)
    draw.text((x1 + 18, y1 + 14), title, fill="#1b1b1b", font=title_font)
    desc_y = y1 + 56
    for line in desc.split("\n"):
        draw.text((x1 + 18, desc_y), line, fill="#2d2d2d", font=body_font)
        desc_y += 28


def draw_arrow(draw: ImageDraw.ImageDraw, start, end, *, fill="#5f6b73", width=6):
    draw.line([start, end], fill=fill, width=width)
    x1, y1 = start
    x2, y2 = end
    if x2 >= x1:
        arrow = [(x2, y2), (x2 - 18, y2 - 10), (x2 - 18, y2 + 10)]
    else:
        arrow = [(x2, y2), (x2 + 18, y2 - 10), (x2 + 18, y2 + 10)]
    draw.polygon(arrow, fill=fill)


def make_pipeline_figure(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1800, 920), "#f6f8fb")
    draw = ImageDraw.Draw(img)

    title_font = load_font(36, bold=True)
    subtitle_font = load_font(22)
    box_title = load_font(28, bold=True)
    box_body = load_font(20)
    small_font = load_font(18)

    draw.text((60, 40), "三视图蛋壳数量估计系统总流程", fill="#12344d", font=title_font)
    draw.text((60, 95), "从图像分割、体积特征提取到监督回归预测的完整工程链路", fill="#506273", font=subtitle_font)

    draw_box(draw, (70, 180, 420, 350), "步骤1：三视图输入",
             "每组样本包含\n顶视图 top\n侧视图 side_a / side_b",
             fill="#dff3ff", outline="#6aaed6", title_font=box_title, body_font=box_body)
    draw_box(draw, (500, 180, 850, 350), "步骤2：CV 分割",
             "阈值、形态学与轮廓提取\n获得蛋壳 mask 与候选碎片",
             fill="#e9f9e3", outline="#7abf66", title_font=box_title, body_font=box_body)
    draw_box(draw, (930, 180, 1280, 350), "步骤3：三视图特征",
             "占地面积、填充率、高度比例\n宽度分布、双侧一致性等",
             fill="#fff1d9", outline="#d7a64a", title_font=box_title, body_font=box_body)
    draw_box(draw, (1360, 180, 1710, 350), "步骤4：数量估计",
             "优先使用训练回归模型\n无模型时回退启发式体积密度法",
             fill="#f7e4f4", outline="#b26aa0", title_font=box_title, body_font=box_body)

    draw_arrow(draw, (420, 265), (500, 265))
    draw_arrow(draw, (850, 265), (930, 265))
    draw_arrow(draw, (1280, 265), (1360, 265))

    draw.rounded_rectangle((90, 450, 820, 800), radius=26, fill="#ffffff", outline="#cad5df", width=3)
    draw.text((120, 480), "训练支路", fill="#12344d", font=box_title)
    training_lines = [
        "1. 按“鸡蛋数 / 样本 / 视图”组织训练目录",
        "2. 根据外层文件夹名自动生成标签文件",
        "3. 对每个样本提取同一套三视图体积特征",
        "4. 拟合轻量回归模型并保存为 count_regressor.json",
    ]
    y = 540
    for line in training_lines:
        draw.text((130, y), line, fill="#334e68", font=box_body)
        y += 58

    draw.rounded_rectangle((980, 450, 1710, 800), radius=26, fill="#ffffff", outline="#cad5df", width=3)
    draw.text((1010, 480), "预测输出", fill="#12344d", font=box_title)
    predict_lines = [
        "1. 输出预测鸡蛋数量与置信度",
        "2. 生成结果汇总图，展示三视图与关键指标",
        "3. 保留中间特征，便于后续调参和误差分析",
        "4. 支持批量样本目录处理，便于数据扩充与复验",
    ]
    y = 540
    for line in predict_lines:
        draw.text((1020, y), line, fill="#334e68", font=box_body)
        y += 58

    draw_arrow(draw, (1280, 350), (1280, 450))
    draw_arrow(draw, (1160, 265), (820, 620))
    draw_arrow(draw, (1360, 620), (980, 620))

    draw.text((60, 850), "图 1  系统总体 pipeline：传统视觉分割负责提取稳定几何信息，监督回归负责学习体积特征与鸡蛋数之间的映射。", fill="#4f5d6b", font=small_font)
    img.save(path)


def make_training_figure(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1600, 720), "#fbfcfe")
    draw = ImageDraw.Draw(img)
    title_font = load_font(32, bold=True)
    box_title = load_font(26, bold=True)
    body_font = load_font(19)
    small_font = load_font(17)

    draw.text((50, 40), "训练数据到回归模型的构建流程", fill="#12344d", font=title_font)
    boxes = [
        ((60, 180, 320, 360), "数量目录", "如 1/、2/、3/\n目录名即真实标签", "#eef5ff", "#7aa0d2"),
        ((380, 180, 640, 360), "样本展开", "读取 sample_xxx\n定位 top / side_a / side_b", "#eaf8e4", "#79b66b"),
        ((700, 180, 960, 360), "特征提取", "提取填充率、面积比\n高度比、平衡度等", "#fff3de", "#d6ab59"),
        ((1020, 180, 1280, 360), "回归拟合", "学习特征与鸡蛋数\n之间的映射关系", "#f8e8f7", "#b676af"),
        ((1340, 180, 1540, 360), "模型保存", "输出\ncount_regressor.json", "#e8f6f1", "#68a98d"),
    ]
    for xy, title, desc, fill, outline in boxes:
        draw_box(draw, xy, title, desc, fill=fill, outline=outline, title_font=box_title, body_font=body_font)
    draw_arrow(draw, (320, 270), (380, 270))
    draw_arrow(draw, (640, 270), (700, 270))
    draw_arrow(draw, (960, 270), (1020, 270))
    draw_arrow(draw, (1280, 270), (1340, 270))
    draw.text((60, 610), "图 2  训练支路重点不在重新训练分割网络，而在于把已经可用的三视图体积特征进一步校准为更接近真实数量的回归模型。", fill="#4f5d6b", font=small_font)
    img.save(path)


def configure_document(doc: Document):
    sec = doc.sections[0]
    sec.top_margin = Cm(2.2)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(2.4)
    sec.right_margin = Cm(2.2)
    sec.header_distance = Cm(1.0)
    sec.footer_distance = Cm(1.0)

    style_sizes = {"Normal": 11, "Title": 20, "Heading 1": 16, "Heading 2": 13, "Heading 3": 11}
    for style_name, size in style_sizes.items():
        set_font(doc.styles[style_name], size=size)


def add_cover(doc: Document):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(100)
    p.paragraph_format.space_after = Pt(16)
    run = p.add_run("Eggshell OpenCV 技术说明")
    set_font(run, size=21, bold=True)
    run.font.color.rgb = RGBColor(0x12, 0x34, 0x4D)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    run = p.add_run("三视图蛋壳分割、体积特征提取与数量估计流程")
    set_font(run, size=13)
    run.font.color.rgb = RGBColor(0x42, 0x57, 0x66)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(20)
    run = p.add_run("内容聚焦于技术原理、模块结构与处理流程")
    set_font(run, size=11)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(160)
    run = p.add_run("项目目录：/home/xin/code/eggshell_opencv")
    set_font(run, size=10)

    doc.add_section(WD_SECTION.NEW_PAGE)


def add_intro(doc: Document):
    add_heading(doc, "一、简要说明", 1)
    add_paragraph(
        doc,
        "本技术方案面向鸡蛋壳堆积数量估计问题，核心任务是根据一张顶视图和两张不同方向的侧视图，"
        "推断当前样本大致对应多少个完整鸡蛋。与直接依赖碎片个数、单视图面积或局部形状经验不同，"
        "该方案把问题提升为三视图空间形态理解与体积特征建模问题，因此在技术路线和可扩展性上更具含金量。"
    )
    add_paragraph(
        doc,
        "方案首先利用传统视觉方法完成蛋壳区域分割，然后分别从顶视图和双侧视图中提取占地范围、堆积高度、填充率、宽度分布、双侧一致性等体积相关特征，"
        "再通过监督回归模型学习这些特征与真实鸡蛋数量之间的对应关系。"
        "从方法论上看，这是一条“传统视觉分割 + 三视图体积特征建模 + 监督回归估计”的复合技术路线。"
    )
    add_paragraph(
        doc,
        "该路线的优势在于，一方面能够复用当前已经较为稳定的分割前端，避免过早把问题推向高成本的端到端训练；"
        "另一方面又通过体积特征与监督回归引入学习能力，使系统具备持续标定、持续训练和持续提升的空间。"
        "同时，整个过程保留了清晰的中间特征和可视化输出，便于后续开展误差分析、参数修正与方法扩展。"
    )


def add_architecture(doc: Document):
    add_heading(doc, "二、总体技术路线", 1)
    add_paragraph(
        doc,
        "系统的核心技术路线，是在保持现有 OpenCV 分割链路可用的前提下，利用三视图图像构建稳定的体积相关特征，"
        "再通过监督回归建立从几何特征到鸡蛋数量的映射。整个方案不依赖端到端黑箱输出，而是将问题拆分为分割、特征提取、特征融合、数量估计四个清晰阶段。"
    )
    add_paragraph(
        doc,
        "从功能结构上看，系统可以分为四层。第一层是输入组织层，用于规范训练集和测试集目录；第二层是视觉处理层，"
        "负责生成蛋壳 mask 和候选碎片轮廓；第三层是特征融合层，负责从顶视图与两张侧视图提取体积相关特征；第四层是估计层，"
        "负责在启发式体积密度法与训练回归模型之间进行选择，并输出最终数量结果。"
    )

    add_heading(doc, "三、系统总体 Pipeline", 1)
    doc.add_picture(str(PIPELINE_IMG), width=Cm(16.8))
    p = doc.paragraphs[-1]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_paragraph(
        doc,
        "上图展示了系统从三视图输入到最终数量输出的完整 pipeline。可以看到，传统视觉分割承担的是“提纯输入信息”的工作，"
        "它将蛋壳区域从背景中分离出来，并形成可计算的 mask 与轮廓；而监督回归承担的是“校准数量映射”的工作，"
        "它将前面提取出的几何和体积相关特征映射到更接近真实标签的鸡蛋数量。这样的职责划分清晰，便于后续分别优化分割与估计两部分。"
    )


def add_structure(doc: Document):
    add_heading(doc, "四、模块结构与职责划分", 1)
    add_paragraph(
        doc,
        "当前实现已经从早期的面积法、聚类法和弧度法，收敛为以三视图体积建模为主线的技术结构。核心模块及职责如下。"
    )
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    set_cell_text(table.rows[0].cells[0], "模块或路径", bold=True, size=10)
    set_cell_text(table.rows[0].cells[1], "职责说明", bold=True, size=10)

    rows = [
        ("main.py", "项目主入口。负责命令行参数解析，区分训练模式与预测模式，并调度目录读取、模型加载与结果保存。"),
        ("config/config.yaml", "系统配置文件。用于管理分割参数、启发式体积估计参数、模型文件路径和可视化行为。"),
        ("src/cv/segmentor.py", "传统视觉分割模块。根据图像背景和蛋壳区域特征，生成分割 mask、候选碎片轮廓等中间结果。"),
        ("src/cv/visualizer.py", "结果图生成模块。负责把顶视图、两张侧视图、预测数量、置信度和关键特征汇总成可读性更强的报告式图片。"),
        ("src/eval/evaluator.py", "推理编排模块。负责调用分割、特征提取、数量估计和可视化输出，形成完整预测流程。"),
        ("src/fusion/pair_estimator.py", "三视图特征提取模块。负责把 top、side_a、side_b 中的几何信息转化为统一的体积相关特征。"),
        ("src/fusion/estimator.py", "数量估计核心模块。包含启发式体积密度估计、训练模型加载以及最终预测逻辑。"),
        ("src/train/trainer.py", "训练模块。负责自动生成标签文件、提取训练特征、拟合回归模型并导出模型文件。"),
        ("models/count_regressor.json", "训练得到的轻量回归模型文件，供预测阶段优先使用。"),
        ("outputs/results/", "预测结果输出目录，通常包含结果图、分割 mask 和过程性输出。"),
        ("train_data/ / test_data/", "训练集与测试集目录，二者已经分离，避免互相污染。"),
    ]
    for left, right in rows:
        row = table.add_row().cells
        set_cell_text(row[0], left)
        set_cell_text(row[1], right)


def add_data_layout(doc: Document):
    add_heading(doc, "五、输入数据组织", 1)
    add_heading(doc, "5.1 测试数据组织", 2)
    add_paragraph(
        doc,
        "预测阶段推荐采用“每个样本一个目录、目录内再按视图分文件夹”的组织方式。这样做的优点是图片文件名可以保持原样，"
        "不需要额外重命名，系统仅根据文件夹角色即可识别视图类别。"
    )
    add_paragraph(
        doc,
        "test_data/\n"
        "  sample_001/\n"
        "    top/\n"
        "      IMG_0001.jpg\n"
        "    side_a/\n"
        "      DSC_1032.jpg\n"
        "    side_b/\n"
        "      right_view.png",
        first_line_cm=None
    )

    add_heading(doc, "5.2 训练数据组织", 2)
    add_paragraph(
        doc,
        "训练阶段推荐采用“鸡蛋数量 / 样本编号 / 视图文件夹”的组织方式。外层文件夹名即标签值，例如目录名 3 表示该目录下样本的真实鸡蛋数为 3。"
        "这种组织方式的好处是无需手工编写标签表，系统可以直接从文件夹名生成标签文件。"
    )
    add_paragraph(
        doc,
        "train_data/\n"
        "  2/\n"
        "    sample_001/\n"
        "      top/\n"
        "      side_a/\n"
        "      side_b/\n"
        "  3/\n"
        "    sample_001/\n"
        "      top/\n"
        "      side_a/\n"
        "      side_b/",
        first_line_cm=None
    )


def add_predict_flow(doc: Document):
    add_heading(doc, "六、预测流程详解", 1)
    add_number(doc, "样本读取：系统扫描测试目录，定位每组样本下的 top、side_a、side_b 三个视图文件夹，并读取其中的图像。")
    add_number(doc, "传统视觉分割：对三张图分别执行颜色、阈值或形态学等 CV 处理，生成蛋壳区域 mask 和候选碎片轮廓。")
    add_number(doc, "顶视图信息提取：从 top 视图中提取占地面积、掩码面积、填充率等指标，用于描述蛋壳在水平面的展开程度。")
    add_number(doc, "侧视图信息提取：从 side_a 和 side_b 中提取高度、宽度填充率、纵向堆积形态等指标，用于描述堆体的竖向与横向形态。")
    add_number(doc, "三视图特征融合：将三张图中提取出的局部几何量归一化并汇总成统一的体积相关特征集合。")
    add_number(doc, "估计策略选择：若已存在训练好的回归模型，则优先使用训练模型输出；若模型缺失，则回退到启发式体积密度法。")
    add_number(doc, "结果输出：生成最终鸡蛋数量、置信度、特征摘要，并同步生成结果可视化图片，便于复核和汇报。")
    add_paragraph(
        doc,
        "与早期方案相比，当前预测链路不再把面积法、聚类法或弧度法作为主估计逻辑，而是将这些经验性思路收敛为统一的三视图体积建模问题。"
        "这样可以让估计依据更集中，也更方便围绕体积特征进行训练和校准。"
    )


def add_features(doc: Document):
    add_heading(doc, "七、体积相关特征设计", 1)
    add_paragraph(
        doc,
        "系统当前并非直接重建真实三维网格，而是通过三视图投影构建可解释的体积相关特征。"
        "这些特征的作用不是精确复原蛋壳堆的三维表面，而是尽可能稳定地描述“这一堆蛋壳整体看起来有多大、多高、多满、多对称”。"
    )
    items = [
        "顶视图占地面积比例：描述蛋壳在平面上的总体铺开范围。",
        "顶视图填充率：描述蛋壳区域在其外接包络中的紧凑程度。",
        "侧视图 A / B 填充率：描述不同观察方向下堆体在外接框中的充满程度。",
        "平均高度比例：描述蛋壳堆在侧视图中的相对高度。",
        "宽度填充率：通过逐行宽度统计刻画堆体横向展开是否均匀。",
        "双侧一致性系数：衡量 side_a 和 side_b 两个方向是否平衡，避免单侧视角偶然突出导致偏估。",
        "启发式投影体积与材料体积：在无训练模型时作为保底估计，同时也可作为训练特征之一。",
    ]
    for item in items:
        add_bullet(doc, item)
    add_paragraph(
        doc,
        "这套特征的优势在于具有较好的工程可解释性。即使预测偏差较大，也可以通过检查填充率、高度比或双侧一致性等中间量，"
        "快速定位问题是出在分割、视角采集还是训练样本分布上。"
    )


def add_training(doc: Document):
    add_heading(doc, "八、训练流程与建模思路", 1)
    add_paragraph(
        doc,
        "本项目当前引入的训练，并不是训练一个新的图像分割网络，而是训练“体积特征到鸡蛋数量”的回归模型。"
        "这个设计决策非常关键，因为现阶段分割效果已经接近可用，真正不足的是体积估计参数很难靠人工公式完全校准。"
        "因此，最具性价比的路线，是保留当前分割前端，把学习能力集中在后端映射关系上。"
    )
    doc.add_picture(str(TRAIN_PIPELINE_IMG), width=Cm(16.2))
    p = doc.paragraphs[-1]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_number(doc, "标签生成：系统从训练目录最外层的数字文件夹自动读取标签，无需人工额外维护 CSV。")
    add_number(doc, "特征抽取：对每组训练样本执行与预测阶段一致的分割与三视图特征提取流程。")
    add_number(doc, "样本拼接：把每组样本的特征向量与对应鸡蛋数量组成训练矩阵。")
    add_number(doc, "回归拟合：使用轻量回归模型学习三视图特征与真实数量的非线性关系。")
    add_number(doc, "模型持久化：训练完成后导出为 JSON 文件，供预测阶段直接加载。")
    add_paragraph(
        doc,
        "从技术实现角度讲，这条路线把学习能力集中在“数量映射”而不是“重新学习分割”。"
        "这样既能复用现有分割前端，又能在样本量相对有限的情况下逐步提升数量估计精度。"
    )


def add_output(doc: Document):
    add_heading(doc, "九、输出结果形式", 1)
    add_paragraph(
        doc,
        "系统不仅输出最终数量结果，还会生成一张带有三视图、关键特征和估计摘要的结果图。"
        "这样可以把最终预测值与可核验依据放在同一输出中，便于技术排查与结果复验。"
    )
    outputs = [
        "顶端摘要区：展示预测鸡蛋数量、估计方法、置信度和关键统计值。",
        "中部视图区：左侧显示顶视图，右侧上下显示两张侧视图，形成紧凑的三视图版式。",
        "底部指标区：展示启发式计数、训练计数、填充率、高度比、平衡度等特征摘要。",
        "配套 mask 与过程输出：便于回头排查分割是否失准、视图是否异常。"
    ]
    for item in outputs:
        add_bullet(doc, item)
    add_paragraph(
        doc,
        "结果图的目标不是美观展示，而是提高技术可读性。"
        "因此版式上强调信息聚合、视图并列和文字可辨识度，而不是单纯保留调试截图。"
    )


def add_strengths_and_limits(doc: Document):
    add_heading(doc, "十、技术特点与当前局限", 1)
    add_heading(doc, "10.1 技术特点", 2)
    strengths = [
        "三视图比单视图或双视图更能补足空间信息，体积估计更稳。",
        "训练集中学习的是“特征到数量”的映射，样本需求相对更可控。",
        "系统可解释性强，便于定位误差来源。",
        "输入目录、训练目录、结果输出已经结构化，适合持续积累样本并批量复验。",
    ]
    for item in strengths:
        add_bullet(doc, item)

    add_heading(doc, "10.2 当前局限", 2)
    limits = [
        "体积特征仍然建立在投影视图之上，并不等同于真实三维重建。",
        "传统 CV 分割仍然受背景、反光、曝光和拍摄距离影响。",
        "若训练样本覆盖范围不够，模型在数量边界区间上可能会偏估或欠估。",
        "当前模型仍偏工程启发式，距离高精度物理体积测量还有差距。",
    ]
    for item in limits:
        add_bullet(doc, item)

    add_heading(doc, "10.3 后续优化方向", 2)
    suggestions = [
        "继续扩充 1 至 6 个鸡蛋壳的结构化训练样本，并保证每个数量段的姿态和堆积状态多样化。",
        "在训练与测试时加入更严格的尺度控制，例如固定拍摄距离、角度和背景。",
        "进一步尝试更细的侧视图积分特征，而不是只使用整体高度与填充率。",
        "如后期需要更强精度，可逐步引入深度信息或多视角重建方案。",
    ]
    for item in suggestions:
        add_bullet(doc, item)


def add_conclusion(doc: Document):
    add_heading(doc, "十一、结论", 1)
    add_paragraph(
        doc,
        "当前实现已经从偏经验性的面积统计方案，转向了以三视图体积特征为中心的数量估计方案。"
        "它的重点不在于精确重建完整三维几何，而在于用较低复杂度建立一条可解释、可训练、可复验的数量估计链路。"
    )
    add_paragraph(
        doc,
        "在当前阶段，这条路线兼顾了传统视觉方法的轻量性和监督训练方法的可校准性。"
        "随着训练样本继续按统一结构积累，系统的数量估计稳定性还可以继续提升。"
    )


def build_doc():
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    make_pipeline_figure(PIPELINE_IMG)
    make_training_figure(TRAIN_PIPELINE_IMG)

    doc = Document()
    configure_document(doc)
    add_cover(doc)
    add_intro(doc)
    add_architecture(doc)
    add_structure(doc)
    add_data_layout(doc)
    add_predict_flow(doc)
    add_features(doc)
    add_training(doc)
    add_output(doc)
    add_strengths_and_limits(doc)
    add_conclusion(doc)
    doc.save(str(OUT_DOCX))


def main():
    build_doc()
    print(OUT_DOCX)
    print(PIPELINE_IMG)
    print(TRAIN_PIPELINE_IMG)


if __name__ == "__main__":
    main()
