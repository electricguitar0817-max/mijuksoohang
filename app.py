"""개인 망각곡선 기반 학습 기억도 분석 프로그램."""

from __future__ import annotations

import io

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import font_manager

from forgetting_model import (
    apply_reviews,
    calculate_review_changes,
    calculate_s_values,
    make_review_curve_path,
    memory_without_review,
    total_retention,
)


APP_TITLE = "개인 망각곡선 기반 학습 기억도 분석 프로그램"


def configure_page() -> None:
    """Streamlit 페이지와 Matplotlib 한글 표시 설정."""
    st.set_page_config(page_title=APP_TITLE, page_icon="📉", layout="wide")
    matplotlib.rcParams["axes.unicode_minus"] = False
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in ("Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"):
        if candidate in available_fonts:
            matplotlib.rcParams["font.family"] = candidate
            break


def parse_review_times(raw_text: str) -> tuple[list[float], list[str]]:
    """쉼표로 입력된 복습 시점을 숫자 목록으로 변환한다."""
    if not raw_text.strip():
        return [], []

    review_times: list[float] = []
    errors: list[str] = []
    for item in raw_text.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        try:
            value = float(cleaned)
            if value <= 0:
                errors.append(f"복습 시점 `{cleaned}`: 0보다 커야 합니다.")
            else:
                review_times.append(value)
        except ValueError:
            errors.append(f"복습 시점 `{cleaned}`: 숫자로 입력해야 합니다.")

    return sorted(set(review_times)), errors


def validate_inputs(
    initial_memory: float,
    measurements: pd.DataFrame,
    review_times: list[float],
    analysis_period: float,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """입력값을 검사하고 S 계산에 사용할 측정값만 반환한다."""
    errors: list[str] = []
    warnings: list[str] = []

    if not 0 < initial_memory <= 100:
        errors.append("학습 직후 정답률 k는 0보다 크고 100 이하여야 합니다.")
    if analysis_period <= 0:
        errors.append("전체 분석 기간은 0보다 커야 합니다.")

    cleaned = measurements.copy()
    cleaned["경과 시간"] = pd.to_numeric(cleaned["경과 시간"], errors="coerce")
    cleaned["정답률(%)"] = pd.to_numeric(cleaned["정답률(%)"], errors="coerce")
    cleaned = cleaned.dropna(how="all")

    if cleaned.empty:
        errors.append("S를 계산할 측정 데이터를 한 개 이상 입력해 주세요.")
        return cleaned, errors, warnings

    if cleaned[["경과 시간", "정답률(%)"]].isna().any().any():
        errors.append("측정 데이터의 경과 시간과 정답률은 모두 숫자여야 합니다.")
    if (cleaned["경과 시간"] <= 0).any():
        errors.append("측정 데이터의 경과 시간은 모두 0보다 커야 합니다.")
    if (cleaned["경과 시간"] > analysis_period).any():
        errors.append("모든 측정 데이터의 경과 시간은 전체 분석 기간 안에 있어야 합니다.")
    if ((cleaned["정답률(%)"] < 0) | (cleaned["정답률(%)"] > 100)).any():
        errors.append("모든 정답률은 0~100 사이여야 합니다.")
    if (cleaned["정답률(%)"] <= 0).any():
        errors.append("S 계산에 사용하는 정답률은 로그 계산을 위해 0보다 커야 합니다.")

    invalid_for_s = cleaned["정답률(%)"] >= initial_memory
    if invalid_for_s.any():
        bad_rows = ", ".join(str(index + 1) for index in cleaned.index[invalid_for_s])
        errors.append(
            f"측정값 {bad_rows}행의 정답률이 초기 기억량 k보다 크거나 같습니다. "
            "S 계산을 위해 각 측정 정답률은 k보다 작아야 합니다."
        )

    outside_reviews = [time for time in review_times if time > analysis_period]
    if outside_reviews:
        outside_text = ", ".join(f"{time:g}" for time in outside_reviews)
        warnings.append(
            f"분석 기간 밖의 복습 시점({outside_text})은 그래프와 계산에서 제외했습니다."
        )

    return cleaned, errors, warnings


def build_strategy_text(
    initial_memory: float,
    forgetting_rate: float,
    average_memory: float,
    review_changes: pd.DataFrame,
    time_unit: str,
) -> list[str]:
    """계산 결과에 기반한 간단한 학습 전략 문장을 만든다."""
    messages: list[str] = []
    initial_loss = forgetting_rate * initial_memory

    if initial_loss >= 5:
        messages.append(
            f"학습 직후 기억 손실 속도가 약 {initial_loss:.2f}%p/{time_unit}로 크게 나타나므로, "
            "첫 복습을 이른 시점에 배치하는 것이 좋습니다."
        )
    else:
        messages.append(
            f"학습 직후 기억 손실 속도는 약 {initial_loss:.2f}%p/{time_unit}입니다. "
            "현재 감소 속도를 기준으로 복습 간격을 조절해 보세요."
        )

    if review_changes.empty:
        messages.append("복습 시점을 추가하면 복습 전후 기억도와 평균 기억도의 변화를 비교할 수 있습니다.")
    elif review_changes["상승량(%p)"].mean() >= 15:
        messages.append("복습 후 기억도가 크게 상승하므로, 입력한 복습 전략은 기억 회복에 효과적입니다.")
    else:
        messages.append("복습 직전 기억도가 비교적 높아 상승량이 작습니다. 복습 간격을 조금 늘려 비교해 볼 수 있습니다.")

    if average_memory < 60:
        messages.append("분석 기간의 평균 기억도가 낮으므로 복습 간격을 더 짧게 설정하는 것이 좋습니다.")
    elif average_memory < 80:
        messages.append("평균 기억도는 보통 수준입니다. 중요한 내용은 복습 간격을 조금 더 짧게 잡아 보세요.")
    else:
        messages.append("평균 기억도가 높은 편입니다. 현재 복습 간격을 유지하며 실제 퀴즈 결과를 추가해 보세요.")

    messages.append("시간이 지날수록 손실 속도의 절댓값은 작아지지만 기억도 자체도 낮아지므로 정기적인 복습이 필요합니다.")
    return messages


def figure_to_png(figure: plt.Figure) -> bytes:
    """보고서 삽입용 PNG 데이터를 만든다."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=200, bbox_inches="tight")
    return buffer.getvalue()


def main() -> None:
    configure_page()

    st.title(APP_TITLE)
    st.caption("에빙하우스의 망각곡선을 개인 퀴즈 결과에 맞추고, 복습 효과와 기억 손실률을 분석합니다.")

    with st.expander("사용한 수학 모델 보기", expanded=False):
        st.latex(r"R(t)=ke^{-St}")
        st.latex(r"S=-\frac{\ln(R(t)/k)}{t}")
        st.latex(r"R'(t)=-Ske^{-St}=-SR(t)")
        st.latex(r"R(r_i^+)=R(r_i^-)+w(100-R(r_i^-))")
        st.markdown(
            "`S`는 이 앱에서 **망각 계수**입니다. 값이 클수록 기억도가 더 빠르게 감소합니다. "
            "복습 순간에는 함수가 불연속적으로 상승하므로 그 시점의 미분값은 정의하지 않습니다."
        )

    st.sidebar.header("기본 설정")
    time_unit = st.sidebar.radio("시간 단위", ["시간", "일"], horizontal=True)
    initial_memory = st.sidebar.number_input(
        "학습 직후 정답률 k (%)",
        min_value=0.0,
        max_value=100.0,
        value=100.0,
        step=1.0,
    )
    analysis_period = st.sidebar.number_input(
        f"전체 분석 기간 ({time_unit})",
        min_value=0.1,
        value=24.0 if time_unit == "시간" else 14.0,
        step=1.0,
    )
    target_time = st.sidebar.number_input(
        f"상세 분석 시점 ({time_unit})",
        min_value=0.0,
        value=float(analysis_period) / 2,
        step=0.5,
        help="이 시점의 기억도 R(t)와 기억 손실률 R'(t)를 따로 표시합니다.",
    )
    raw_review_times = st.sidebar.text_input(
        f"복습 시점 ({time_unit}, 쉼표로 구분)",
        value="6, 12, 18" if time_unit == "시간" else "1, 3, 7",
        help="예: 1, 3, 7",
    )
    review_weight = st.sidebar.slider(
        "복습 효과 가중치 w",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.05,
        help="0이면 회복 없음, 1이면 복습 직후 100%로 회복합니다.",
    )

    st.subheader("1. 실제 퀴즈 측정 데이터")
    default_data = pd.DataFrame(
        {
            "경과 시간": [1.0, 6.0, 12.0] if time_unit == "시간" else [1.0, 3.0, 7.0],
            "정답률(%)": [88.0, 70.0, 52.0],
        }
    )
    measurements = st.data_editor(
        default_data,
        num_rows="dynamic",
        width="stretch",
        column_config={
            "경과 시간": st.column_config.NumberColumn(
                f"경과 시간 ({time_unit})", min_value=0.0, format="%.2f"
            ),
            "정답률(%)": st.column_config.NumberColumn(
                "정답률 (%)", min_value=0.0, max_value=100.0, format="%.2f"
            ),
        },
        key=f"measurements_{time_unit}",
    )

    review_times, review_parse_errors = parse_review_times(raw_review_times)
    cleaned_data, validation_errors, warnings = validate_inputs(
        initial_memory, measurements, review_times, analysis_period
    )
    validation_errors = [*review_parse_errors, *validation_errors]
    if target_time > analysis_period:
        validation_errors.append("상세 분석 시점은 전체 분석 기간 안에 있어야 합니다.")

    for warning in warnings:
        st.warning(warning)
    if validation_errors:
        for error in validation_errors:
            st.error(error)
        st.stop()

    valid_reviews = [time for time in review_times if time <= analysis_period]
    s_values = calculate_s_values(
        initial_memory,
        cleaned_data["경과 시간"].to_numpy(),
        cleaned_data["정답률(%)"].to_numpy(),
    )
    forgetting_rate = float(np.mean(s_values))

    result_data = cleaned_data.copy()
    result_data[f"개별 S (1/{time_unit})"] = s_values
    result_data["모델 예측 정답률(%)"] = memory_without_review(
        result_data["경과 시간"].to_numpy(), initial_memory, forgetting_rate
    )

    dense_times = np.linspace(0.0, analysis_period, 800)
    baseline_memory = memory_without_review(dense_times, initial_memory, forgetting_rate)
    reviewed_memory = apply_reviews(
        dense_times, initial_memory, forgetting_rate, valid_reviews, review_weight
    )
    # 복습 사이 구간에서 R'(t)=-S*R(t). 복습 순간의 미분값은 정의되지 않는다.
    baseline_derivative = -forgetting_rate * baseline_memory
    reviewed_derivative = -forgetting_rate * reviewed_memory

    review_changes_raw = calculate_review_changes(
        initial_memory, forgetting_rate, valid_reviews, review_weight
    )
    review_changes = pd.DataFrame(
        [
            {
                f"복습 시점({time_unit})": change.time,
                "복습 직전 기억도(%)": change.before,
                "복습 직후 기억도(%)": change.after,
                "상승량(%p)": change.increase,
            }
            for change in review_changes_raw
        ]
    )

    total_memory = total_retention(
        analysis_period, initial_memory, forgetting_rate, valid_reviews, review_weight
    )
    average_memory = total_memory / analysis_period
    baseline_total = total_retention(
        analysis_period, initial_memory, forgetting_rate, [], review_weight
    )
    baseline_average = baseline_total / analysis_period

    st.subheader("2. 개인 망각곡선 분석 결과")
    metric_columns = st.columns(4)
    metric_columns[0].metric("초기 기억량 k", f"{initial_memory:.2f}%")
    metric_columns[1].metric(f"개인 망각 계수 S (1/{time_unit})", f"{forgetting_rate:.5f}")
    metric_columns[2].metric(
        "복습 반영 평균 기억도",
        f"{average_memory:.2f}%",
        delta=f"{average_memory - baseline_average:+.2f}%p",
        help="delta는 복습이 없을 때의 평균 기억도와 비교한 값입니다.",
    )
    metric_columns[3].metric(
        f"총 기억 유지량 (%·{time_unit})",
        f"{total_memory:.2f}",
    )

    target_memory = float(
        apply_reviews(
            np.array([target_time]),
            initial_memory,
            forgetting_rate,
            valid_reviews,
            review_weight,
        )[0]
    )
    target_is_review = any(np.isclose(target_time, review) for review in valid_reviews)
    st.markdown(f"**상세 분석 시점: 학습 후 {target_time:g}{time_unit}**")
    target_columns = st.columns(3)
    target_columns[0].metric("복습 반영 기억도 R(t)", f"{target_memory:.2f}%")
    target_columns[1].metric(
        "기억 손실률 R'(t)",
        "정의되지 않음" if target_is_review else f"{-forgetting_rate * target_memory:.2f}%p/{time_unit}",
    )
    target_columns[2].metric(
        "복습 없는 기억도",
        f"{float(memory_without_review(target_time, initial_memory, forgetting_rate)):.2f}%",
    )
    if target_is_review:
        st.info("선택한 시점은 복습으로 기억도가 불연속적으로 상승하므로 그 순간의 미분값은 정의되지 않습니다.")

    st.markdown("**개인 기억도 함수**")
    st.latex(rf"R(t)={initial_memory:.2f}e^{{-{forgetting_rate:.5f}t}}")
    st.markdown(
        f"복습 사이 구간에서 기억 손실률은 "
        rf"$R'(t)=-{forgetting_rate:.5f}R(t)$ 입니다."
    )

    display_result = result_data.copy()
    numeric_columns = display_result.select_dtypes(include="number").columns
    display_result[numeric_columns] = display_result[numeric_columns].round(4)
    st.dataframe(display_result, width="stretch", hide_index=True)
    st.download_button(
        "측정 및 계산 결과 CSV 다운로드",
        data=display_result.to_csv(index=False).encode("utf-8-sig"),
        file_name="개인_망각곡선_분석결과.csv",
        mime="text/csv",
    )

    st.subheader("3. 시간에 따른 기억도 그래프")
    memory_figure, memory_axis = plt.subplots(figsize=(11, 6))
    memory_axis.scatter(
        cleaned_data["경과 시간"],
        cleaned_data["정답률(%)"],
        color="#111827",
        s=65,
        zorder=5,
        label="실제 측정 데이터",
    )
    memory_axis.plot(
        dense_times,
        baseline_memory,
        color="#6B7280",
        linestyle="--",
        linewidth=2,
        label="복습 없는 예측 망각곡선",
    )
    review_path_times, review_path_values = make_review_curve_path(
        analysis_period,
        initial_memory,
        forgetting_rate,
        valid_reviews,
        review_weight,
    )
    memory_axis.plot(
        review_path_times,
        review_path_values,
        color="#2563EB",
        linewidth=2.5,
        label="복습 반영 기억도",
    )
    for index, review_time in enumerate(valid_reviews):
        memory_axis.axvline(
            review_time,
            color="#DC2626",
            linestyle=":",
            linewidth=1.5,
            alpha=0.8,
            label="복습 시점" if index == 0 else None,
        )
    memory_axis.set(
        title="시간에 따른 개인 기억도 변화",
        xlabel=f"학습 후 경과 시간 ({time_unit})",
        ylabel="기억도 또는 정답률 (%)",
        xlim=(0, analysis_period),
        ylim=(0, 105),
    )
    memory_axis.grid(alpha=0.25)
    memory_axis.legend()
    memory_figure.tight_layout()
    st.pyplot(memory_figure, width="stretch")
    st.download_button(
        "기억도 그래프 PNG 다운로드",
        data=figure_to_png(memory_figure),
        file_name="시간에_따른_기억도.png",
        mime="image/png",
    )
    plt.close(memory_figure)

    st.subheader("4. 시간에 따른 기억 손실률 그래프")
    derivative_figure, derivative_axis = plt.subplots(figsize=(11, 5))
    derivative_axis.plot(
        dense_times,
        baseline_derivative,
        color="#6B7280",
        linestyle="--",
        linewidth=2,
        label="복습 없는 R'(t)",
    )
    derivative_axis.plot(
        dense_times,
        reviewed_derivative,
        color="#7C3AED",
        linewidth=2.5,
        label="복습 반영 구간별 R'(t)",
    )
    for index, review_time in enumerate(valid_reviews):
        derivative_axis.axvline(
            review_time,
            color="#DC2626",
            linestyle=":",
            linewidth=1.5,
            alpha=0.8,
            label="미분 불가능한 복습 시점" if index == 0 else None,
        )
    derivative_axis.axhline(0, color="#111827", linewidth=0.8)
    derivative_axis.set(
        title="시간에 따른 기억 손실률",
        xlabel=f"학습 후 경과 시간 ({time_unit})",
        ylabel=f"기억도의 변화율 (%p/{time_unit})",
        xlim=(0, analysis_period),
    )
    derivative_axis.grid(alpha=0.25)
    derivative_axis.legend()
    derivative_figure.tight_layout()
    st.pyplot(derivative_figure, width="stretch")
    st.download_button(
        "기억 손실률 그래프 PNG 다운로드",
        data=figure_to_png(derivative_figure),
        file_name="시간에_따른_기억손실률.png",
        mime="image/png",
    )
    plt.close(derivative_figure)

    st.subheader("5. 복습 전후 기억도 비교")
    if review_changes.empty:
        st.info("분석 기간 안에 입력된 복습 시점이 없습니다.")
    else:
        st.dataframe(review_changes.round(3), width="stretch", hide_index=True)

    st.subheader("6. 학습 전략 해석")
    for message in build_strategy_text(
        initial_memory, forgetting_rate, average_memory, review_changes, time_unit
    ):
        st.write(f"- {message}")

    with st.expander("적분과 평균 기억도 계산 설명"):
        st.latex(r"\text{총 기억 유지량}=\int_0^T R(t)\,dt")
        st.latex(r"\text{평균 기억도}=\frac{1}{T}\int_0^T R(t)\,dt")
        st.write(
            "복습 순간에는 기억도가 갑자기 상승하므로 전체 기간을 복습 시점별 구간으로 나누고, "
            "각 구간의 지수감소함수를 적분한 뒤 합했습니다."
        )


if __name__ == "__main__":
    main()
