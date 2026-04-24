"""
数据加载和解析
"""
import os
import glob
import numpy as np
import pandas as pd
from config import DATA_DIR, ADULTERANT_MAPPING


class DataLoader:
    def __init__(self, data_dir: str = DATA_DIR):
        self.data_dir = data_dir
        self.data_index = []

    def scan_files(self):
        """扫描所有.dat文件并解析元数据"""
        dat_files = glob.glob(os.path.join(self.data_dir, '**', '*.dat'), recursive=True)
        print(f"找到 {len(dat_files)} 个.dat文件")

        for file_path in dat_files:
            metadata = self._parse_metadata(file_path)
            if metadata:
                self.data_index.append(metadata)

        print(f"成功解析 {len(self.data_index)} 个文件的元数据")
        return self.data_index

    def _parse_metadata(self, file_path):
        """从文件路径解析元数据"""
        try:
            parts = file_path.replace('\\', '/').split('/')

            # 目录层级：有轮次 (掺假体系/第X轮/比例/文件) vs 无轮次 (掺假体系/比例/文件)
            candidate_round = parts[-3]
            has_round = '轮' in candidate_round

            if has_round:
                adulterant_info = parts[-4]
                round_num = self._extract_round(candidate_round)
                ratio_str = parts[-2]
            else:
                adulterant_info = parts[-3]
                round_num = 1
                ratio_str = parts[-2]

            return {
                'file_path': file_path,
                'adulterant_type': self._extract_adulterant_type(adulterant_info),
                'round': round_num,
                'ratio_str': ratio_str,
                'olive_ratio': self._parse_ratio(ratio_str),
                'filename': parts[-1],
                'adulterant_info': adulterant_info,
            }
        except Exception as e:
            print(f"解析文件路径失败: {file_path}, 错误: {e}")
            return None

    def _extract_adulterant_type(self, adulterant_info):
        """提取掺假物类型"""
        for keyword, adulterant_type in ADULTERANT_MAPPING.items():
            if keyword in adulterant_info:
                return adulterant_type
        return 'unknown'

    def _extract_round(self, round_str):
        """提取轮次数字"""
        numbers = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5,
                   '1': 1, '2': 2, '3': 3, '4': 4, '5': 5}
        for char in round_str:
            if char in numbers:
                return numbers[char]
        return 0

    def _parse_ratio(self, ratio_str):
        """解析比例字符串，如 10:1 -> 10/(10+1) = 0.909"""
        ratio_str = ratio_str.replace('：', ':')
        try:
            parts = ratio_str.split(':')
            if len(parts) == 2:
                olive, adulterant = float(parts[0]), float(parts[1])
                return olive / (olive + adulterant)
        except:
            pass
        return 0.0

    def load_spectrum(self, file_path):
        """读取单个.dat文件，返回 (ex_wavelengths, em_wavelengths, eem_matrix)"""
        try:
            # 跳过前3行头部信息
            data = pd.read_csv(file_path, sep='\t', skiprows=3, header=None)
            ex_wavelengths = data.iloc[:, 0].values
            eem_matrix = data.iloc[:, 1:].values

            # 从第一行读取发射波长
            with open(file_path, 'r', encoding='utf-8') as f:
                first_line = f.readline()
                em_wavelengths = np.array(
                    [float(x) for x in first_line.split('\t')[1:] if x.strip()]
                )

            return ex_wavelengths, em_wavelengths, eem_matrix

        except Exception as e:
            print(f"读取文件失败: {file_path}, 错误: {e}")
            return None, None, None

    def load_all_data(self):
        """加载所有数据，返回 (spectra, labels, metadata)"""
        if not self.data_index:
            self.scan_files()

        spectra, labels, metadata_list = [], [], []
        print(f"开始加载 {len(self.data_index)} 个光谱文件...")

        for i, meta in enumerate(self.data_index):
            if (i + 1) % 50 == 0:
                print(f"  进度: {i+1}/{len(self.data_index)}")

            _, _, eem = self.load_spectrum(meta['file_path'])
            if eem is not None:
                spectra.append(eem)
                labels.append(meta['olive_ratio'])
                metadata_list.append(meta)

        print(f"成功加载 {len(spectra)} 个光谱")
        return np.array(spectra), np.array(labels), metadata_list