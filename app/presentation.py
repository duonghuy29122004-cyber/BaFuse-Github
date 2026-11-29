from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from rag.rag_ui import reset_rag_conversation


def nominal_rpt_cycles(part: str, group: str, rpt: str | int) -> int | None:
    """Quy RPT ordinal sang tuổi chu kỳ danh nghĩa 48 cycle/RPT."""
    if (part in {"1", "2"} and group in {"1", "2", "3", "4"}) or (
        part == "3" and group in {"7", "8", "9", "10"}
    ):
        return 48 * int(rpt)
    return None


def build_rag_battery_context(result: dict[str, Any]) -> dict[str, Any]:
    """
    Chuyển kết quả model/PyDMA thành context JSON cho RAG.

    Context chỉ chứa identity, model, predicted SoH, reference SoH, ba estimate
    LLI/LAM, RMSE fit và QC. External metrics chỉ là số đã lưu, không làm thay
    selection hay model. PyDMA estimate phải được gắn nhãn estimate/unavailable
    thay vì coi là ground truth.
    """
    identity = result["identity"]
    cell = str(identity["physical_cell_id"])
    prefix = f"G{identity['group']}-"
    if cell.startswith(prefix):
        cell = cell[len(prefix):]
    degradation = result.get("degradation", {})
    details = result.get("degradation_details", {})
    return {
        "part": str(identity["part"]),
        "group": str(identity["group"]),
        "cell": cell,
        "rpt": int(identity["rpt_index"]),
        "model": str(result["model_name"]),
        "predicted_soh": _finite_number(result.get("predicted_soh_percent")),
        "saved_label_soh": _finite_number(result.get("label_soh_percent")),
        "lli_percent": _finite_number(degradation.get("LLI (%)")),
        "lam_anode_percent": _finite_number(degradation.get("LAM Anode (%)")),
        "lam_cathode_percent": _finite_number(degradation.get("LAM Cathode (%)")),
        "pydma_fit_rmse_mV": details.get("fit_rmse_mV"),
        "pydma_qc_status": details.get("status"),
        "pydma_unavailable_reason": details.get("reason"),
        "reference_soh_available": result.get("label_soh_percent") is not None,
    }


def _metric_card(label: str, value: str, help_text: str | None = None) -> None:
    with st.container(border=True):
        st.metric(label, value, help=help_text)


def _plot_curve(title: str, values: list[float], color: str) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if not values:
        st.info("N/A — no valid, verified curve is available for this RPT.")
        return
    progress = np.linspace(0.0, 100.0, len(values))
    figure = go.Figure(
        go.Scatter(
            x=progress,
            y=values,
            mode="lines",
            line={"color": color, "width": 2.6},
            name=title,
            hovertemplate="Progress: %{x:.1f}%<br>Voltage: %{y:.4f} V<extra></extra>",
        )
    )
    figure.update_layout(
        height=330,
        margin={"l": 18, "r": 18, "t": 18, "b": 18},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        showlegend=False,
        xaxis_title="Normalized progress (%)",
        yaxis_title="Voltage (V)",
        font={"color": "#334155"},
        xaxis={"gridcolor": "#edf1f5"},
        yaxis={"gridcolor": "#edf1f5"},
    )
    st.plotly_chart(figure, use_container_width=True, config={"displaylogo": False})


def _render_model_evaluation(result: dict[str, Any]) -> None:
    st.markdown('<div class="section-title">Model Evaluation</div>', unsafe_allow_html=True)
    validation = result.get("validation_metrics")
    external = result.get("external_metrics")
    scopes = (
        ("Validation · frozen selected checkpoint", validation, "validation"),
        ("External Test · one-time frozen evaluation", external, "external"),
    )
    for title, metrics, prefix in scopes:
        st.markdown(f"**{title}**")
        columns = st.columns(3)
        if not isinstance(metrics, dict):
            values = ("N/A", "N/A", "N/A")
        elif prefix == "validation":
            values = tuple(
                _format_metric(metrics.get(key))
                for key in ("validation_mae_pp", "validation_rmse_pp", "validation_r2")
            )
        else:
            values = tuple(
                _format_metric(metrics.get(key))
                for key in ("external_mae_pp", "external_rmse_pp", "external_r2")
            )
        for column, label, value in zip(columns, ("MAE (pp)", "RMSE (pp)", "R²"), values):
            with column:
                _metric_card(label, value)


def _format_metric(value: Any) -> str:
    number = _finite_number(value)
    return f"{number:.3f}" if number is not None else "N/A"


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def render_prediction(result: dict[str, Any]) -> None:
    """
    Hiển thị curve, predicted/reference SoH, benchmark và degradation.

    "Reference SoH" là tỷ lệ capacity Step 4 RPT/BoL đã lưu. "Predicted SoH"
    là output từ frozen checkpoint, còn MAE là sai khác tuyệt đối percentage
    points. Degradation cards chỉ có giá trị từ saved diagnostic estimate;
    REVIEW/missing không được hiển thị là estimate verified.
    """
    identity = result["identity"]
    cycles = nominal_rpt_cycles(str(identity["part"]), str(identity["group"]), identity["rpt_index"])
    cycle_suffix = f" (cycle {cycles})" if cycles is not None else ""
    st.caption(
        ("Validated upload · " if result.get("new_data") else
         f"Verified RPT: Part {identity['part']} · Group {identity['group']} · ") +
        f"{identity['physical_cell_id']} · RPT{identity['rpt_index']}{cycle_suffix} · "
        f"Model: {result['model_name']}"
    )
    if result.get("prediction_status") != "frozen_checkpoint_inference":
        reason = result.get("prediction_reason") or result.get("prediction_status")
        st.warning(f"Prediction unavailable for this model/input: {reason}")

    st.markdown('<div class="section-title">Input Visualization</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        _plot_curve("Discharge Curve — Step 4", result["step4_curve"], "#168c91")
    with right:
        _plot_curve("Charge Curve — Step 10", result["step10_curve"], "#3276b1")

    st.markdown('<div class="section-title">SoH Results</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        _metric_card(
            "Predicted SoH (%)",
            _format_metric(result.get("predicted_soh_percent")),
        )
    with right:
        _metric_card(
            "Reference SoH (%)",
            _format_metric(result.get("label_soh_percent")),
            help_text=(
                "Capacity ratio to the same-cell BoL."
            ),
        )
    if result.get("label_soh_percent") is None:
        st.caption(f"Label unavailable: {result.get('label_status', 'no exact saved label')}.")

    if result.get("mae_percentage_points") is not None:
        _metric_card("Absolute error (percentage points)", _format_metric(result["mae_percentage_points"]))
    if result.get("soh_processing_s") is not None:
        st.caption(f"SoH processing: {result['soh_processing_s']:.3f} s.")
    if timing := result.get("runtime_timing"):
        st.caption(f"Model forward: {timing['forward_s'] * 1000:.1f} ms.")

    _render_model_evaluation(result)

    st.markdown('<div class="section-title">Degradation Diagnosis</div>', unsafe_allow_html=True)
    degradation = result["degradation"]
    columns = st.columns(3)
    for column, name in zip(columns, ("LLI (%)", "LAM Anode (%)", "LAM Cathode (%)")):
        with column:
            _metric_card(name, _format_metric(degradation.get(name)))
    details = result.get("degradation_details", {})
    if not details.get("verified_saved_charge_result"):
        st.caption(f"Charge diagnosis unavailable: {details.get('reason') or details.get('status')}.")
    if details.get("elapsed_s") is not None:
        st.caption(f"PyDMA: {details['elapsed_s']:.2f} s · {details['status']}")
    for label, fit in details.get("fit_details", {}).items():
        st.caption(f"{label} fit RMSE: {fit['fit_rmse_mV']:.2f} mV · "
                   f"{fit['accepted_runs']}/{fit['total_attempts']} attempts accepted")
    if curve := details.get("fit_curve"):
        figure = go.Figure()
        figure.add_scatter(x=curve["measured_q"], y=curve["measured_v"], mode="lines", name="Measured")
        figure.add_scatter(x=curve["fitted_q"], y=curve["fitted_v"], mode="lines", name="PyDMA fit")
        figure.update_layout(title="Charge pseudo-OCV fit", xaxis_title="Normalized capacity",
                             yaxis_title="Voltage (V)")
        st.plotly_chart(figure, use_container_width=True)

    if (
        result.get("prediction_status") == "frozen_checkpoint_inference"
        and _finite_number(result.get("predicted_soh_percent")) is not None
        and st.button("Explain with RAG", type="primary")
    ):
        context = build_rag_battery_context(result)
        if st.session_state.get("rag_battery_context") != context:
            reset_rag_conversation(st.session_state)
        st.session_state["rag_battery_context"] = context
        st.session_state["pending_main_navigation"] = "RAG Assistant"
        st.rerun()
