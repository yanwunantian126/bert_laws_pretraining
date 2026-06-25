# import os
import re
# import random
import json
# import sys
from tqdm import tqdm
# from hanziconv import HanziConv
from data.data_paths import raw_json_path, cleaned_json_path
# content = "]{.mark}[第三条 排水应当遵循科学规划、配套建设、雨污分流、综合利用的原则。"

"""
清洗laws.json，包括：
1、全角转半角
2、去除首尾的空格、换行符、#等字符
3、去除条文编号：第一条、第二条、第三条、第一章 XXXX 第一条 等
4、删除一些包含特殊字符的法律、修改修正法律等

输出数据格式：
[
    {
        "title": "中华人民共和国对外关系法",
        "sentences": [
            "为了发展对外关系,维护国家主权、安全、发展利益,维护和发展人民利益,建设社会主义现代化强国,实现中华民族伟大复兴,促进世界和平与发展,推动构建人类命运共同体,根据宪法,制定本法。",
            "中华人民共和国发展同各国的外交关系和经济、文化等各领域的交流与合作,发展同联合国等国际组织的关系,适用本法。",
            "中华人民共和国坚持以马克思列宁主义、毛泽东思想、邓小平理论、\"三个代表\"重要思想、科学发展观、习近平新时代中国特色社会主义思想为指导,发展对外关系,促进友好交往。",
            "中华人民共和国坚持独立自主的和平外交政策,坚持互相尊重主权和领土完整、互不侵犯、互不干涉内政、平等互利、和平共处的五项原则。",
            "中华人民共和国坚持和平发展道路,坚持对外开放基本国策,奉行互利共赢开放战略。"
        ]
    }
]
"""

# content = content.replace("]{.mark}[", " ")
# print(content)
# sys.exit(0)

"""
        "title": "淮南市建筑市场管理条例",
        "sentences": [
            "为了加强建筑市场管理，规范建筑市场秩序，保证建设工程质量，保护建筑活动当事人的合法权益，根据有关法律、法规的规定，结合本市实际，制定本条例。",
            " 第二条 本条例适用于在本市行政区域内从事下列活动的单位和个人： （一）各种房屋建筑及其有关的土木工程、设备安装、防腐保温、管线敷设、装饰等建设工程的勘察、设计、施工； （二）房屋建筑构配件、预拌商品混凝土、非标准件的生产、加工、经营； （三）建筑市场中介服务； （四）建筑市场监督管理。",
            " 国家直接管理的建设工程，国家另有规定的，按其规定执行。",
            "市人民政府建设行政主管部门负责本市建筑市场的监督管理工作，主要职责是： （一）负责组织实施国家和省有关建筑市场管理的法律、法规和本条例； （二）依照国家法律、法规和本条例的规定，建立健全建筑市场管理的规章制度，规范完善市场交易行为； （三）监督管理建设工程的发包、承包和招标、投标工作； （四）负责建设工程质量监督、造价管理和施工安全的管理工作； （五）监督检查建设工程发包承包合同的签订工作； （六）依法查处违法行为，维护建筑市场秩序。",
            " 市建筑管理部门受市人民政府建设行政主管部门委托具体负责本市建筑市场的管理工作。",
            "县人民政府建设行政主管部门负责本行政区域内的建筑市场管理工作。",
            "工商行政管理部门、质量技术监督管理部门和其他有关行政管理部门依据有关法律、法规及本条例的规定，协同建设行政主管部门做好建筑市场的监督管理工作。",
            "建筑市场实行统一管理、公平竞争和合法交易的原则，禁止分割、封锁或者垄断建筑市场等不正当的竞争行为。",
            "对违反本条例的行为，任何单位和个人都有权举报，对维护建筑市场秩序做出显著成绩的单位和个人，建设行政主管部门应给予表彰或奖励。",
            "第二章 资质管理 第七条 从事建设工程的勘察、设计、施工、监理等建筑活动的单位，应当依法取得相应的资质。",
            "国家规定实行执业资格注册制度的建设工程专业技术人员，应当依法取得执业资格，并按规定注册后方可从事注册范围内的建设工程活动。",

        "title": "佛山市排水管理条例",
        "sentences": [
            "为了加强本市排水管理，保障排水设施安全运行，防治水污染和内涝灾害，保障公民生命、财产安全和公共安全，保护生态环境，根据《中华人民共和国水污染防治法》《城镇排水与污水处理条例》等法律法规，结合本市实际，制定本条例。",
            "]{.mark}[第二条 本条例适用于本市行政区域内排水及其设施的规划、建设、管理、维护与保护等活动。",
            "]{.mark}[农业生产排水、工业废水处理以及河道防洪管理，按照有关法律、法规执行。",

        "title": "汕尾市农村建房条例",
        "sentences": [
            "为了规范农村建房管理，保障农村住宅质量安全，保护农村村民合法权益，推进实施乡村振兴战略，根据[《中华人民共和国土地管理法》](http://mp.weixin.qq.com/s?__biz=MzI5NTA2OTMxNg==&mid=2247484947&idx=1&sn=8181e90635132b5a03746412d811cf1e&chksm=ec5875f8db2ffcee603d361bf01f8e40487a6c8dbad94bb1d84ad9dbe84b238d56a4c346ae0e&scene=21#wechat_redirect)[《中华人民共和国城乡规划法》](http://mp.weixin.qq.com/s?__biz=MzI5NTA2OTMxNg==&mid=2247487039&idx=1&sn=929b726e3c61c5e629e0a52abcb88be1&chksm=ec587dd4db2ff4c2969434a3de7b4cbd42cfaa01e727a9e1762a90e899678405e120699da390&scene=21#wechat_redirect)等有关法律法规，结合我市实际，制定本条例。",
            "]{.mark}[第二条 本条例适用于本市行政区域内城镇开发边界外农村住宅的新建、改建、扩建、重建及其监督管理。",
            "]{.mark}[第三条 农村建房应当遵循规划先行、先批后建、节约集约、保障安全、生态宜居的原则。",

        "title": "中华人民共和国宪法修正案（2018年）",
        "sentences": [
            "第二款\"社会主义制度是中华人民共和国的根本制度。",
            "\"后增写一句，内容为:\"中国共产党领导是中国特色社会主义最本质的特征。",
            "\" 第三十七条 宪法第三条第三款\"国家行政机关、审判机关、检察机关都由人民代表大会产生，对它负责，受它监督。",
            "\"修改为:\"国家行政机关、监察机关、审判机关、检察机关都由人民代表大会产生，对它负责，受它监督。",
        
        "title": "安徽省社会治安综合治理条例",
        "sentences": [
            "]{.smallcaps} 为加强社会治安综合治理，维护国家和社会安定，保障改革开放和社会主义现代化建设的顺利进行，根据全国人民代表大会常务委员会《关于加强社会治安综合治理的决定》及有关法律、法规，结合本省实际，制定本条例。",
            "[第二条]{.smallcaps} 维护社会治安，保障社会稳定，是全社会的共同任务，必须动员和组织全社会的力量，运用政治的、法律的、行政的

        "title": "山东省人民代表大会常务委员会关于修改《山东省人民代表大会常务委员会人事任免办法》等四件地方性法规的决定",
        "sentences": [
            "修改为：\"为了保障省人民代表大会常务委员会依法行使任免权，根据《中华人民共和国地方各级人民代表大会和地方各级人民政府组织法》《中华人民共和国监察法》《中华人民共和国人民法院组织法》和《中华人民共和国人民检察院组织法》等法律，结合本省实际，制定本办法。",
            "\"2.将第二条修改为：\"省人民代表大会常务委员会对权限范围内的国家机关工作人员的任免事项，适用本办法。",

        "title": "云南省公路路政管理条例",
        "sentences": [
            "为加强公路路政管理，维护公路路产不受侵占和破坏，保障公路完好畅通，发展公路事业，根据《[中华人民共和国公路管理条例](http://law.npc.gov.cn:80/FLFG/flfgByID.action?txtid=2&flfgID=3895&showDetailType=QW)》等有关法律、法规，结合我省实际，制定本条例。",
            "本条例适用于我省行政区域内的国道、省道、县道和乡道的公路路政管理。",
            "高等级公路的路政管理按照《[云南省高等级公路管理条例](http://law.npc.gov.cn:80/FLFG/flfgByID.action?txtid=76&flfgID=71109&showDetailType=QW)》执行，《[云南省高等级公路管理条例](http://law.npc.gov.cn:80/FLFG/flfgByID.action?txtid=76&flfgID=71109&showDetailType=QW)》没有作出规定的，依照本条例执行。",
            "专用公路的路政管理，参照本条例执行。",
"""

# 以下数据存在一些问题，包括：有特殊符号、修改/修正条文
ignore_titles = [
    "中华人民共和国宪法修正案（2018年）",
    "安徽省社会治安综合治理条例", 
    "山东省人民代表大会常务委员会关于修改《山东省人民代表大会常务委员会人事任免办法》等四件地方性法规的决定", 
    "汕尾市农村建房条例", 
    "佛山市排水管理条例", 
    "淮南市建筑市场管理条例",
    "青岛市全民义务植树条例",
    "晋中市漳河流域生态保护与修复条例",
    "江西省统计管理条例"
]

def full_to_half(text):
    """将全角字符转换为半角字符"""
    result = []
    for char in text:
        code = ord(char)
        # 全角空格直接转换为半角空格
        if code == 0x3000:
            code = 0x0020
        # 其他全角字符（如全角字母、数字、标点）转换为半角
        elif 0xFF01 <= code <= 0xFF5E:
            code -= 0xFEE0
        result.append(chr(code))
    return ''.join(result)


def load_data():
    with open(raw_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data
    # return [item["content"] for item in data]

def strip_head(content):
    # 删除法规的“第一条”之前的部分
    idx = content.find("第一条")
    if idx > 0:
        return content[idx:].strip()
    return ""

def remove_item_head(text):
    # 删除以“第一条”、“第二条”等开头的部分
    # 匹配模式：第 + 中文数字或阿拉伯数字 + 条
    # pattern = r'^第[一二三四五六七八九十百\d]+条'
    # return re.sub(pattern, '', text)
    # 同时支持匹配“第xx章 中文标题 第yy条”格式
    # 匹配模式1：第 + 中文数字/阿拉伯数字 + 章 + 中文标题 + 第 + 中文数字/阿拉伯数字 + 条
    # "第二章 电力设施规划\n\n第七条\n有关部门编制的电力发展规划应当经本级人民政府批准后实施。",
    # "第二章　规划\n\n    第六条　市、县（市）教育行政部门应当会同本级规划行政部门、国土行政部门，根据教育事业发展规划、城乡规划和土地利用总体规划，组织编制中小学校、幼儿园布局专项规划。",
    #             "# \n\n# 第三章 矿山开采的安全保障\n\n第十六条\n矿山开采必须编制作业规程，明确规定保证作业人员安全的技术措施和组织措施，并根据情况的变化及时修改和补充。",
    # "\\\n     第八十一条\n  有下列情形之一的，按非法占地处理，由县级以上人民政府土地行政主管部门责令退还非法占用的土地，对违反土地利用总体规划擅自将农用地改为建设用地的，限期拆除在非法占用的土地上新建的建筑物和其他设施，恢复土地原状；对符合土地利用总体规划的，没收新建的建筑物和其他设施，可以并处非法占用土地每平方米50元以上150元以下的罚款：（一）未经批准擅自占用土地利用总体规划划定的城市、村庄和集镇建设用地范围外的土地进行非农业建设的；（二）超过批准用地数量或者用地界限占用土地的；（三）土地使用权被依法收回，有关当事人拒不交还土地的；（四）临时使用土地期满，逾期不归还又不办理续用手续的。",
    pattern_chapter = r'^第[零一二三四五六七八九十\d]+[章节][ 　]*[\u4e00-\u9fa5 、]+\n* *第[一二三四五六七八九十百\d]+条'
    pattern_chapter2 = r'^[0123456789]+.[ 　]*[\u4e00-\u9fa5 、]+\n* *第[一二三四五六七八九十百\d]+条'
    # 匹配模式2：仅第xx条格式
    pattern_article = r'^第[零一二三四五六七八九十百\d]+条'
    pattern_item = r'^[(（][零一二三四五六七八九十百\d]+[）)]'
    
    # 先尝试匹配带章节的格式
    text = re.sub(pattern_chapter, '', text)
    text = re.sub(pattern_chapter2, '', text)
    # 再匹配仅条款的格式
    text = re.sub(pattern_article, '', text)
    text = re.sub(pattern_item, '', text)
    return text
# s = "第三章　房地产转让\n\n第十条 下列情形属房地产转让行为：\n\n（一）买卖、赠与、交换房地产的"
# # s = s.replace("　", "")
# print(remove_item_head(s).strip())
# sys.exit(0)

def split_sentences(text):
    sentences = re.split(r'([。！？])', text)
    result = []
    for i in range(0, len(sentences)-1, 2):
        sentence = (sentences[i] + sentences[i+1]).strip(" 　\n\t#")
        if sentence.find("http") != -1:
            continue
        if sentence:
            sentence = remove_item_head(sentence)
            sentence = sentence.strip(" 　\n\t\\#")
            sentence = sentence.replace("\n\n", "")
            sentence = sentence.replace("　", "")
            sentence = re.sub(r'[\n \\]+', ' ', sentence)
            sentence = remove_item_head(sentence).strip()
            result.append(sentence)
    return result

"""
def split_long_sentence(sentence, max_length=100):
    result = []
    while len(sentence) > max_length:
        split_pos = -1
        for punct in ['，', '；', '、', '：', ' ']:
            pos = sentence.rfind(punct, 0, max_length)
            if pos != -1:
                split_pos = pos
                break
        
        if split_pos == -1:
            return []
        
        part = sentence[:split_pos].strip()
        if len(part) >= 20:
            result.append(part)
        sentence = sentence[split_pos+1:].strip()
    
    if sentence and len(sentence) >= 20:
        result.append(sentence)
    
    return result
"""


def main():
    # output_dir = os.path.join(os.getcwd(), "split")
    # os.makedirs(output_dir, exist_ok=True)

    datas = load_data()
    results = []
    for data in tqdm(datas):
        title = data["title"]
        if title in ignore_titles:
            continue
        if title.find("修改") != -1 or title.find("修正") != -1:
            continue
        # content = data["content"].replace("　", " ")
        content = full_to_half(data["content"])
        if content.find("mark") != -1:
            continue
        content = content.replace("\u00a0", " ")
        content = content.replace("]{.mark}[", " ")
        content = content.replace("**", "")
        content = strip_head(content)
        sentences = split_sentences(content)
        if len(sentences) > 0:
            results.append({"title": title, "sentences": sentences})
    
    # 保存清洗后的数据
    with open(cleaned_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

if __name__ == '__main__':
    main()