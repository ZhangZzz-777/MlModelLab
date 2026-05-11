@echo off
chcp 65001 >nul
echo ============================================
echo    ML Model Lab - 打包工具
echo ============================================
echo.

echo [1] 检查依赖...
pip show pyinstaller >nul 2>&1
if errorlevel 1 (
    echo 正在安装 PyInstaller...
    pip install pyinstaller
)

echo.
echo [2] 开始打包...
echo 这可能需要几分钟时间，请耐心等待...
echo.

pyinstaller build.spec --clean

echo.
echo ============================================
if exist "dist\MLModelLab\MLModelLab.exe" (
    echo [成功] 打包完成！
    echo.
    echo 输出目录: dist\MLModelLab\
    echo 可执行文件: MLModelLab.exe
    echo.
    echo 您可以将 dist\MLModelLab 整个文件夹
    echo 复制到其他电脑直接运行，无需配置环境。
) else (
    echo [失败] 打包过程中出现错误，请检查输出信息。
)
echo ============================================
echo.

pause