@echo off
REM ==============================================================================
REM Docker Build and Run Script for Underwater Acoustic Classification
REM ==============================================================================

SET IMAGE_NAME=acoustic-classifier
SET CONTAINER_NAME=acoustic-inference

echo.
echo ============================================
echo   Underwater Acoustic Classification
echo   Docker Build and Run Helper
echo ============================================
echo.

IF "%1"=="build" GOTO BUILD
IF "%1"=="run" GOTO RUN
IF "%1"=="ensemble" GOTO ENSEMBLE
IF "%1"=="cnn" GOTO CNN
IF "%1"=="lgbm" GOTO LGBM
IF "%1"=="xgb" GOTO XGB
IF "%1"=="yamnet" GOTO YAMNET
IF "%1"=="shell" GOTO SHELL
IF "%1"=="clean" GOTO CLEAN
GOTO HELP

:BUILD
echo [BUILD] Building Docker image...
docker build -t %IMAGE_NAME% .
echo [BUILD] Done! Image: %IMAGE_NAME%
GOTO END

:RUN
echo [RUN] Running with default settings (ensemble)...
echo [RUN] Input: %2
echo [RUN] Output: %3
IF "%2"=="" (
    echo ERROR: Please provide input path
    echo Usage: docker_run.bat run "C:\path\to\audio" "C:\path\to\output"
    GOTO END
)
IF "%3"=="" (
    docker run --rm -v "%2":/data -v "%CD%\output":/output %IMAGE_NAME%
) ELSE (
    docker run --rm -v "%2":/data -v "%3":/output %IMAGE_NAME%
)
GOTO END

:ENSEMBLE
echo [ENSEMBLE] Running Ensemble model...
docker run --rm -v "%2":/data -v "%CD%\output":/output %IMAGE_NAME% --input /data --output /output/ensemble_results.json --model ensemble
GOTO END

:CNN
echo [CNN] Running CNN model...
docker run --rm -v "%2":/data -v "%CD%\output":/output %IMAGE_NAME% --input /data --output /output/cnn_results.json --model cnn
GOTO END

:LGBM
echo [LGBM] Running LightGBM model...
docker run --rm -v "%2":/data -v "%CD%\output":/output %IMAGE_NAME% --input /data --output /output/lgbm_results.json --model lgbm
GOTO END

:XGB
echo [XGB] Running XGBoost model...
docker run --rm -v "%2":/data -v "%CD%\output":/output %IMAGE_NAME% --input /data --output /output/xgb_results.json --model xgb
GOTO END

:YAMNET
echo [YAMNET] Running YAMNet model...
docker run --rm -v "%2":/data -v "%CD%\output":/output %IMAGE_NAME% --input /data --output /output/yamnet_results.json --model yamnet
GOTO END

:SHELL
echo [SHELL] Opening interactive shell...
docker run --rm -it -v "%2":/data -v "%CD%\output":/output --entrypoint /bin/bash %IMAGE_NAME%
GOTO END

:CLEAN
echo [CLEAN] Removing Docker image...
docker rmi %IMAGE_NAME%
echo [CLEAN] Done!
GOTO END

:HELP
echo Usage: docker_run.bat [command] [input_path] [output_path]
echo.
echo Commands:
echo   build              Build the Docker image
echo   run [in] [out]     Run with default ensemble model
echo   ensemble [in]      Run Ensemble model (CNN + LightGBM + XGBoost)
echo   cnn [in]           Run CNN model only
echo   lgbm [in]          Run LightGBM model only
echo   xgb [in]           Run XGBoost model only
echo   yamnet [in]        Run YAMNet Ocean Classifier
echo   shell [in]         Open interactive shell in container
echo   clean              Remove Docker image
echo.
echo Examples:
echo   docker_run.bat build
echo   docker_run.bat run "D:\test_audio" "D:\results"
echo   docker_run.bat ensemble "D:\test_audio"
echo   docker_run.bat cnn "D:\test_audio"
echo.
GOTO END

:END
echo.
