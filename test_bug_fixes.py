# coding: utf-8
import ast
import re
import warnings
import pytest

def test_no_duplicate_imports():
    """测试问题1: 没有重复导入相同模块"""
    with open('Text+Classification+using+python,+scikit+and+nltk.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    tree = ast.parse(content)
    imports = []
    
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                for alias in node.names:
                    imports.append(f"{node.module}.{alias.name}")
    
    duplicates = [item for item in imports if imports.count(item) > 1]
    assert len(duplicates) == 0, f"发现重复导入: {list(set(duplicates))}"


def test_no_jupyter_notebook_markers():
    """测试问题5: 没有Jupyter Notebook残留标记"""
    with open('Text+Classification+using+python,+scikit+and+nltk.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    jupyter_markers = re.findall(r'# In\[\d+\]:', content)
    assert len(jupyter_markers) == 0, f"发现Jupyter Notebook残留标记: {jupyter_markers}"


def test_imports_at_top():
    """测试问题4: 所有import集中在文件最开头"""
    with open('Text+Classification+using+python,+scikit+and+nltk.py', 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    import_lines = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('import ') or stripped.startswith('from '):
            import_lines.append(i)
    
    if import_lines:
        first_code_line = None
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped and not stripped.startswith('#'):
                if not (stripped.startswith('import ') or stripped.startswith('from ')):
                    first_code_line = i
                    break
        
        if first_code_line is not None:
            late_imports = [line_num for line_num in import_lines if line_num > first_code_line]
            assert len(late_imports) == 0, f"发现import不在文件开头位置，在第{late_imports}行"


def test_sgdclassifier_no_n_iter():
    """测试问题3: SVM参数已更新，不使用过时的n_iter参数"""
    with open('Text+Classification+using+python,+scikit+and+nltk.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    assert 'n_iter=' not in content, "发现使用过时参数n_iter="
    assert 'max_iter=' in content, "未找到更新后的参数max_iter="


def test_sgdclassifier_no_error():
    """测试SGDClassifier使用max_iter参数不会抛出异常"""
    from sklearn.linear_model import SGDClassifier
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        clf = SGDClassifier(loss='hinge', penalty='l2', alpha=1e-3, max_iter=5, random_state=42)
        
        deprecation_warnings = [warning for warning in w if issubclass(warning.category, DeprecationWarning)]
        assert len(deprecation_warnings) == 0, f"发现DeprecationWarning: {deprecation_warnings}"


def test_nltk_non_interactive_download():
    """测试问题2: NLTK使用非交互式下载"""
    with open('Text+Classification+using+python,+scikit+and+nltk.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    assert 'nltk.download()' not in content, "发现交互式的nltk.download()调用，会导致脚本卡住"
    assert 'quiet=True' in content, "未使用quiet=True进行非交互式下载"
    assert "nltk.download('popular'" in content or 'nltk.download("popular"' in content, "未指定下载具体的NLTK数据包"


def test_main_script_runs():
    """测试主脚本可以正常导入，无语法错误"""
    import subprocess
    import sys
    
    result = subprocess.run(
        [sys.executable, '-c', "import ast; ast.parse(open('Text+Classification+using+python,+scikit+and+nltk.py').read())"],
        capture_output=True,
        text=True,
        timeout=30
    )
    
    assert result.returncode == 0, f"脚本有语法错误: {result.stderr}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
