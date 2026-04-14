# coding: utf-8
"""
单元测试文件
测试修复后的代码是否解决了所有问题
"""

import ast
import re
import unittest
import warnings


class TestNoDuplicateImports(unittest.TestCase):
    """测试问题1: 不应有重复导入"""
    
    def test_no_duplicate_imports(self):
        """验证没有重复导入相同模块"""
        with open('Text+Classification+using+python,+scikit+and+nltk.py', 'r', encoding='utf-8') as f:
            content = f.read()
        
        tree = ast.parse(content)
        
        imports = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module
                for alias in node.names:
                    key = f"from {module} import {alias.name}"
                    line = node.lineno
                    if key in imports:
                        imports[key].append(line)
                    else:
                        imports[key] = [line]
        
        duplicates = {k: v for k, v in imports.items() if len(v) > 1}
        
        self.assertEqual(len(duplicates), 0, 
                        f"发现重复导入: {duplicates}")


class TestNLTKNonInteractiveDownload(unittest.TestCase):
    """测试问题2: NLTK应使用非交互式下载"""
    
    def test_no_interactive_nltk_download(self):
        """验证没有交互式NLTK下载调用"""
        with open('Text+Classification+using+python,+scikit+and+nltk.py', 'r', encoding='utf-8') as f:
            content = f.read()
        
        pattern = r'nltk\.download\s*\(\s*\)'
        matches = re.findall(pattern, content)
        
        self.assertEqual(len(matches), 0, 
                        f"发现交互式NLTK下载调用: nltk.download()，应使用 nltk.download('package_name')")
    
    def test_nltk_download_with_package_name(self):
        """验证NLTK下载使用具体包名"""
        with open('Text+Classification+using+python,+scikit+and+nltk.py', 'r', encoding='utf-8') as f:
            content = f.read()
        
        pattern = r'nltk\.download\s*\(\s*[\'"][^\'"]+[\'"]'
        matches = re.findall(pattern, content)
        
        self.assertGreater(len(matches), 0, 
                          "应使用 nltk.download('package_name') 格式")


class TestSVMNoDeprecatedParameter(unittest.TestCase):
    """测试问题3: SVM不应使用过时参数"""
    
    def test_no_n_iter_parameter(self):
        """验证没有使用过时的n_iter参数"""
        with open('Text+Classification+using+python,+scikit+and+nltk.py', 'r', encoding='utf-8') as f:
            content = f.read()
        
        pattern = r'n_iter\s*='
        matches = re.findall(pattern, content)
        
        self.assertEqual(len(matches), 0, 
                        "发现过时参数 n_iter，应使用 max_iter")
    
    def test_uses_max_iter_parameter(self):
        """验证使用正确的max_iter参数"""
        with open('Text+Classification+using+python,+scikit+and+nltk.py', 'r', encoding='utf-8') as f:
            content = f.read()
        
        pattern = r'max_iter\s*='
        matches = re.findall(pattern, content)
        
        self.assertGreater(len(matches), 0, 
                          "应使用 max_iter 参数替代 n_iter")


class TestImportsAtFileBeginning(unittest.TestCase):
    """测试问题4: 导入应在文件开头"""
    
    def test_imports_at_beginning(self):
        """验证所有import语句在文件开头"""
        with open('Text+Classification+using+python,+scikit+and+nltk.py', 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        first_non_import_line = None
        first_import_line = None
        last_import_line = None
        in_docstring = False
        docstring_char = None
        
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            
            if not stripped:
                continue
            
            if in_docstring:
                if docstring_char in stripped:
                    in_docstring = False
                continue
            
            if stripped.startswith('"""') or stripped.startswith("'''"):
                docstring_char = '"""' if stripped.startswith('"""') else "'''"
                if stripped.count(docstring_char) >= 2:
                    continue
                in_docstring = True
                continue
            
            if stripped.startswith('#'):
                continue
            
            if 'import ' in stripped:
                if first_import_line is None:
                    first_import_line = i
                last_import_line = i
            elif first_import_line is not None and first_non_import_line is None:
                first_non_import_line = i
        
        if first_non_import_line is None:
            return
        
        self.assertLessEqual(last_import_line, first_non_import_line,
                            f"导入分散在文件中: 首个非导入代码在行{first_non_import_line}，"
                            f"但最后一个导入在行{last_import_line}")


class TestNoJupyterMarkers(unittest.TestCase):
    """测试问题5: 不应有Jupyter Notebook残留标记"""
    
    def test_no_jupyter_markers(self):
        """验证没有Jupyter Notebook残留标记"""
        with open('Text+Classification+using+python,+scikit+and+nltk.py', 'r', encoding='utf-8') as f:
            content = f.read()
        
        pattern = r'#\s*In\[\d+\]:'
        matches = re.findall(pattern, content)
        
        self.assertEqual(len(matches), 0, 
                        f"发现 {len(matches)} 处Jupyter Notebook残留标记")


class TestCodeFunctionality(unittest.TestCase):
    """测试代码功能正常"""
    
    def test_svm_classifier_instantiation(self):
        """验证SVM分类器可以正常实例化"""
        from sklearn.linear_model import SGDClassifier
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            
            clf = SGDClassifier(loss='hinge', penalty='l2', alpha=1e-3, max_iter=5, random_state=42)
            
            deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
            
            self.assertEqual(len(deprecation_warnings), 0,
                           f"SVM分类器实例化时产生DeprecationWarning: {deprecation_warnings}")


if __name__ == '__main__':
    unittest.main(verbosity=2)
