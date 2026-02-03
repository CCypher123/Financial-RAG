from requests import post, get
from json import loads
import os
from tqdm import tqdm
from re import match
import re
import time


class fin_report_crawler(object):
    def __init__(self):
        self.request_orgId_url = "http://www.cninfo.com.cn/new/information/topSearch/query"
        self.request_fileLink_url = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
        self.request_pdf_url = "http://static.cninfo.com.cn/"

        self.report_type = {
            "年报": "category_ndbg_szsh;",
            "半年报": "category_bndbg_szsh;",
            "一季报": "category_yjdbg_szsh;",
            "三季报": "category_sjdbg_szsh;",
        }

        # 一些情况下加 UA 更稳一点
        self.headers = {
            "User-Agent": "Mozilla/5.0",
            "Referer": "http://www.cninfo.com.cn/",
        }

    # ---------- 工具函数 ----------
    @staticmethod
    def sanitize_filename(name: str) -> str:
        # 去掉 Windows 不允许的字符 + 去掉多余空白
        name = re.sub(r'[\\/:*?"<>|\r\n]+', "_", name).strip()
        return name

    @staticmethod
    def parse_keywords(raw: str):
        # 支持：逗号/中文逗号/空格/分号 分隔
        parts = re.split(r"[,\s，;；]+", raw.strip())
        return [p for p in parts if p]

    # ---------- 公司选择 ----------
    def search_company(self, keyword: str):
        r_init = post(self.request_orgId_url, data={"keyWord": keyword}, headers=self.headers)
        json_init = loads(r_init.text)
        return json_init

    def pick_company_record(self, keyword: str):
        """
        根据简称/代码搜索公司，返回一个选定的 record（包含 code/orgId/zwjc 等）
        """
        json_init = self.search_company(keyword)

        if len(json_init) > 1:
            print(f"\n关键词 [{keyword}] 查询结果不唯一：")
            for index, item in enumerate(json_init):
                print("{0: <3}{1:{3:}<10}{2:{3:}<10}".format(index, item.get('zwjc', ''), item.get('code', ''), chr(12288)))

            while True:
                try:
                    select_no = int(input("请输入序号选择："))
                    if 0 <= select_no < len(json_init):
                        record = json_init[select_no]
                        print("-" * 10 + "选择的是：" + "-" * 10)
                        print("{0:{2:}<10}{1:{2:}<10}".format(record.get('zwjc', ''), record.get('code', ''), chr(12288)))
                        return record
                except:
                    pass
                print("序号输入不合法，请重试。")

        elif len(json_init) == 1:
            record = json_init[0]
            print(f"\n关键词 [{keyword}] 查询到公司：{record.get('zwjc','')} {record.get('code','')}")
            return record
        else:
            print(f"\n关键词 [{keyword}] 未找到相关公司，跳过。")
            return None

    # ---------- 查询条件（只输入一次） ----------
    def build_query_type(self):
        print("-" * 10 + "定期报告类型选择" + "-" * 10)
        for index, item in enumerate(self.report_type.items()):
            print("{0: <3}{1:{2:}<8}".format(index, item[0], chr(12288)))

        input_query_type = input("请输入报表类型序号（可多选，如 0123），回车确认：").strip()
        query_type = ""
        picked = []
        for num in input_query_type:
            if num.isdigit() and int(num) < len(self.report_type):
                type_name, type_code = list(self.report_type.items())[int(num)]
                picked.append(type_name)
                query_type += type_code

        if not query_type:
            # 默认年报
            query_type = self.report_type["年报"]
            picked = ["年报"]
        print("-" * 10 + "本次选择类型：" + ",".join(picked) + "-" * 10)
        return query_type

    def build_query_period(self):
        query_period = None
        while not query_period:
            query_start_date = input("请输入开始日期（报告发布日期，YYYY-MM-DD）：").strip()
            query_end_date = input("请输入结束日期（报告发布日期，YYYY-MM-DD）：").strip()
            if match(r"^\d{4}-\d{2}-\d{2}$", query_start_date) and match(r"^\d{4}-\d{2}-\d{2}$", query_end_date):
                query_period = query_start_date + "~" + query_end_date
            else:
                print("时间格式不正确，请重新输入。")
        return query_period

    # ---------- 查询报告 ----------
    def query_reports_for_company(self, record, query_type: str, query_period: str):
        """
        对某家公司查询公告记录（PDF）
        """
        query_post_data = {
            "stock": record["code"] + "," + record["orgId"],
            "seDate": query_period,
            "category": query_type,
            "pageSize": 30,
            "pageNum": 1,
            "tabName": "fulltext",
        }

        r_report_query = post(self.request_fileLink_url, data=query_post_data, headers=self.headers)
        json_report_query = loads(r_report_query.text)

        total_record = []
        total_record_num = json_report_query.get("totalRecordNum", 0)
        total_record += json_report_query.get("announcements", [])

        while len(total_record) < total_record_num:
            query_post_data["pageNum"] += 1
            r_report_query = post(self.request_fileLink_url, data=query_post_data, headers=self.headers)
            json_report_query = loads(r_report_query.text)
            total_record += json_report_query.get("announcements", [])

        # 只保留 PDF
        total_record = [r for r in total_record if r.get("adjunctType") == "PDF"]
        return total_record

    # ---------- 下载 ----------
    def download_reports_for_company(self, record, records_ls, exclude_abstract: bool = True):
        """
        exclude_abstract=True 时，过滤标题含“摘要”的文件
        """
        save_folder = "./data/"
        os.makedirs(save_folder, exist_ok=True)

        save_path = os.path.join(save_folder, f"{record.get('zwjc','')}{record.get('code','')}")
        os.makedirs(save_path, exist_ok=True)

        # 过滤摘要
        if exclude_abstract:
            records_ls = [r for r in records_ls if "摘要" not in (r.get("announcementTitle") or "")]

        if not records_ls:
            print(f"  - {record.get('zwjc','')} {record.get('code','')}：无可下载 PDF（可能都被摘要过滤了）")
            return

        print(f"  - 开始下载：{record.get('zwjc','')} {record.get('code','')}，共 {len(records_ls)} 份")
        for r in tqdm(records_ls, desc=f"{record.get('code','')}"):
            full_url = self.request_pdf_url + r["adjunctUrl"]
            title = r.get("announcementTitle") or "未命名公告"
            file_name = self.sanitize_filename(title) + ".pdf"
            file_path = os.path.join(save_path, file_name)

            # 已存在就跳过
            if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
                continue

            # 简单重试
            for _ in range(3):
                try:
                    resp = get(full_url, headers=self.headers, timeout=30)
                    if resp.status_code == 200 and resp.content:
                        with open(file_path, "wb") as f:
                            f.write(resp.content)
                        break
                except:
                    time.sleep(1)

        print(f"  - 完成：{record.get('zwjc','')} {record.get('code','')}")

    # ---------- 批量：一次输入多个公司 ----------
    def batch_query_and_download(self):
        raw = input("请输入公司简称或股票代码（多个用逗号/空格分隔）：").strip()
        keywords = self.parse_keywords(raw)
        if not keywords:
            print("未输入任何公司，退出。")
            return

        # 只问一次
        query_type = self.build_query_type()
        query_period = self.build_query_period()

        # 摘要开关
        while True:
            x = input("是否过滤摘要文件？(Y/N，默认Y)：").strip().lower()
            if x in ("", "y", "yes"):
                exclude_abstract = True
                break
            if x in ("n", "no"):
                exclude_abstract = False
                break
            print("输入不合法，请输入 Y 或 N。")

        # 是否直接下载
        while True:
            x = input("查询后是否直接下载？(Y/N，默认Y)：").strip().lower()
            if x in ("", "y", "yes"):
                auto_download = True
                break
            if x in ("n", "no"):
                auto_download = False
                break
            print("输入不合法，请输入 Y 或 N。")

        print("\n" + "=" * 50)
        print("开始批量处理：", keywords)
        print("时间范围：", query_period)
        print("过滤摘要：", exclude_abstract)
        print("自动下载：", auto_download)
        print("=" * 50)

        for kw in keywords:
            record = self.pick_company_record(kw)
            if not record:
                continue

            print("-" * 10 + f"查询：{record.get('zwjc','')} {record.get('code','')}" + "-" * 10)
            records = self.query_reports_for_company(record, query_type, query_period)
            print(f"共查询到 {len(records)} 条 PDF（未过滤摘要前）")

            if not auto_download:
                # 打印标题
                show_ls = records if not exclude_abstract else [r for r in records if "摘要" not in (r.get("announcementTitle") or "")]
                print(f"列表（按需下载）：共 {len(show_ls)} 条")
                for i, r in enumerate(show_ls[:50], 1):
                    print(f"{i: <4}{r.get('announcementTitle','')}")
                x = input("是否下载该公司的以上文件？(Y/N，默认N)：").strip().lower()
                if x not in ("y", "yes"):
                    print("跳过下载。\n")
                    continue

            self.download_reports_for_company(record, records, exclude_abstract=exclude_abstract)
            print()

        print("全部公司处理完成！")


if __name__ == "__main__":
    fin_report_crawler().batch_query_and_download()