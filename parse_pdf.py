import pdfplumber
import re
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
from openpyxl.utils import get_column_letter

pdf_path = "/Users/littlemay/.hermes/document_cache/doc_a8f7772206c2____-7.pdf"


def parse_page(text):
    data = {}

    m = re.search(r'海关编号：(\d+)', text)
    data['海关编号'] = m.group(1) if m else ''

    m = re.search(r'预录入编号：(\w+)', text)
    data['预录入编号'] = m.group(1) if m else ''

    m = re.search(r'出口日期\n(\d{8})', text)
    data['出口日期'] = m.group(1) if m else ''

    m = re.search(r'申报日期\n(\d{8})', text)
    data['申报日期'] = m.group(1) if m else ''

    m = re.search(r'出口口岸\(\d+\)\n([\u4e00-\u9fa5]+)', text)
    data['出口口岸'] = m.group(1) if m else ''

    m = re.search(r'境内收发货人\(\w+\)\n([\u4e00-\u9fa5\uff08\uff09\u300a\u300b]+)', text)
    data['境内收发货人'] = m.group(1).strip() if m else ''

    m = re.search(r'运输方式\n([\u4e00-\u9fa5]+)', text)
    data['运输方式'] = m.group(1) if m else ''

    m = re.search(r'运输工具名称\n([A-Z\s]+)', text)
    data['运输工具名称'] = m.group(1).strip() if m else ''

    m = re.search(r'提运单号\n([A-Z0-9]+)', text)
    data['提运单号'] = m.group(1) if m else ''

    m = re.search(r'贸易方式\(\d+\)\n([\u4e00-\u9fa5]+)', text)
    data['贸易方式'] = m.group(1) if m else ''

    m = re.search(r'运抵国（地区）\(\d+\)\n([\u4e00-\u9fa5]+)', text)
    data['运抵国'] = m.group(1) if m else ''

    m = re.search(r'指运港（地区）\(\d+\)\n([\u4e00-\u9fa5\uff08\uff09]+)', text)
    data['指运港'] = m.group(1) if m else ''

    m = re.search(r'境内货源地\(\d+\)\n([\u4e00-\u9fa5]+)', text)
    data['境内货源地'] = m.group(1) if m else ''

    m = re.search(r'成交方式\n([A-Z]+)', text)
    data['成交方式'] = m.group(1) if m else ''

    m = re.search(r'合同协议号\n(\d+)', text)
    data['合同协议号'] = m.group(1) if m else ''

    m = re.search(r'件数\n(\d+)', text)
    data['件数'] = m.group(1) if m else ''

    m = re.search(r'包装种类\n([\u4e00-\u9fa5]+)', text)
    data['包装种类'] = m.group(1) if m else ''

    m = re.search(r'毛重（千克）\n([\d.]+)', text)
    data['毛重'] = m.group(1) if m else ''

    m = re.search(r'净重（千克）\n([\d.]+)', text)
    data['净重'] = m.group(1) if m else ''

    m = re.search(r'集装箱号\n([A-Z0-9]+)', text)
    data['集装箱号'] = m.group(1) if m else ''

    # 解析商品明细
    items = []
    lines = text.split('\n')
    in_goods = False
    current_item = None

    for line in lines:
        if '商品序号 商品编号' in line:
            in_goods = True
            continue
        if in_goods and ('税费征收情况' in line or '录入员' in line):
            in_goods = False
            if current_item:
                items.append(current_item)
                current_item = None
            break

        if not in_goods:
            continue

        m = re.match(
            r'^(\d+)\s+([\d]+)\s+([^\s]+)\s+法定数量/法定单位\s+([\d.]+)(\S+)\s+([^\s]+)\s+([\d.]+)\s+([\d.]+)\s+([A-Z]+)',
            line,
        )
        if m:
            if current_item:
                items.append(current_item)
            current_item = {
                '商品序号': m.group(1),
                '商品编号': m.group(2),
                '商品名称': m.group(3).strip(),
                '法定数量': m.group(4),
                '法定单位': m.group(5),
                '目的国': m.group(6),
                '单价': m.group(7),
                '总价': m.group(8),
                '币制': m.group(9),
                '规格型号': '',
                '第二数量': '',
                '第二单位': '',
                '申报数量': '',
                '申报单位': '',
            }
        elif current_item and ('申报数量/申报单位' in line):
            m2 = re.search(r'申报数量/申报单位\s+([\d.]+)(\S+)', line)
            if m2:
                current_item['申报数量'] = m2.group(1)
                current_item['申报单位'] = m2.group(2)
        elif current_item and ('第二数量/第二单位' in line):
            m2 = re.search(r'第二数量/第二单位\s+([\d.]+)(\S+)', line)
            if m2:
                current_item['第二数量'] = m2.group(1)
                current_item['第二单位'] = m2.group(2)
        elif current_item and line.startswith('0|0|'):
            spec = line.replace('0|0|', '').strip()
            spec = re.sub(r'货号.*', '', spec).strip()
            current_item['规格型号'] = spec

    if current_item:
        items.append(current_item)

    data['items'] = items
    return data


all_data = []
with pdfplumber.open(pdf_path) as pdf:
    for page in pdf.pages:
        text = page.extract_text()
        if not text or '海关编号' not in text:
            continue

        m = re.search(r'海关编号：(\d+)', text)
        if not m:
            continue
        customs_no = m.group(1)

        page_data = parse_page(text)
        if not page_data.get('items'):
            continue

        existing = next((d for d in all_data if d['海关编号'] == customs_no), None)
        if existing:
            existing['items'].extend(page_data['items'])
        else:
            all_data.append(page_data)

print(f"共解析 {len(all_data)} 张报关单")
for d in all_data:
    print(f"海关编号: {d['海关编号']}, 商品数: {len(d.get('items', []))}")

# 生成Excel
wb = Workbook()
ws = wb.active
ws.title = "报关单商品明细"

headers = [
    "海关编号",
    "预录入编号",
    "出口日期",
    "申报日期",
    "出口口岸",
    "境内收发货人",
    "运输方式",
    "运输工具名称",
    "提运单号",
    "贸易方式",
    "运抵国",
    "指运港",
    "境内货源地",
    "成交方式",
    "合同协议号",
    "件数",
    "包装种类",
    "毛重(kg)",
    "净重(kg)",
    "集装箱号",
    "商品序号",
    "商品编号",
    "商品名称",
    "规格型号",
    "法定数量",
    "法定单位",
    "第二数量",
    "第二单位",
    "申报数量",
    "申报单位",
    "目的国",
    "单价",
    "总价",
    "币制",
]

thin_border = Border(
    left=Side(style='thin'),
    right=Side(style='thin'),
    top=Side(style='thin'),
    bottom=Side(style='thin'),
)

# 表头样式
for col, h in enumerate(headers, 1):
    cell = ws.cell(row=1, column=col, value=h)
    cell.font = Font(bold=True, size=11, color="000000")
    cell.fill = PatternFill(start_color="B4C7DC", end_color="B4C7DC", fill_type="solid")
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = thin_border

# 写入数据
row = 2
for d in all_data:
    for item in d['items']:
        values = [
            d['海关编号'],
            d['预录入编号'],
            d['出口日期'],
            d['申报日期'],
            d['出口口岸'],
            d['境内收发货人'],
            d['运输方式'],
            d['运输工具名称'],
            d['提运单号'],
            d['贸易方式'],
            d['运抵国'],
            d['指运港'],
            d['境内货源地'],
            d['成交方式'],
            d['合同协议号'],
            d['件数'],
            d['包装种类'],
            d['毛重'],
            d['净重'],
            d['集装箱号'],
            item['商品序号'],
            item['商品编号'],
            item['商品名称'],
            item['规格型号'],
            item['法定数量'],
            item['法定单位'],
            item['第二数量'],
            item['第二单位'],
            item['申报数量'],
            item['申报单位'],
            item['目的国'],
            float(item['单价']),
            float(item['总价']),
            item['币制'],
        ]
        for col, v in enumerate(values, 1):
            cell = ws.cell(row=row, column=col, value=v)
            cell.border = thin_border
            cell.alignment = Alignment(
                horizontal="center" if col <= 20 else "left",
                vertical="center",
                wrap_text=True,
            )
        row += 1

# 自动列宽
for col in range(1, len(headers) + 1):
    max_length = 0
    column = get_column_letter(col)
    for cell in ws[column]:
        try:
            if cell.value:
                max_length = max(max_length, len(str(cell.value)))
        except Exception:
            pass
    adjusted_width = min(max_length + 2, 40)
    ws.column_dimensions[column].width = adjusted_width

ws.freeze_panes = "A2"
excel_path = "报关单汇总.xlsx"
wb.save(excel_path)
print(f"\nExcel 已保存到: {excel_path}")
