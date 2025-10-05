# app.py — Welcome / Landing page (no st.switch_page used)
import streamlit as st

st.set_page_config(page_title="OncoScan AI - Welcome", layout="centered", initial_sidebar_state="collapsed")

st.markdown(
    """
    <div style="text-align:center; margin-top:40px;">
      <h1 style="font-size:48px; margin-bottom:6px;">OncoScan AI</h1>
      <p style="font-size:18px; color:#666;">Early detection • Early prevention</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Add navigation button with fallback mechanism
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    button_clicked = st.button("🚀 Start Diagnostic Analysis", type="primary", use_container_width=True)
    if button_clicked:
        # Test if navigation works by checking if we can access the page
        try:
            # Try to navigate using st.switch_page
            st.switch_page("pages/diagnostic_app.py")
        except Exception as e:
            # If navigation fails, set the failure flag
            st.session_state.button_failed = True
            st.error(f"Navigation failed: {e}")
            st.info("Please use the sidebar navigation as backup.")

st.write("---")

# Only show backup navigation if button actually failed
if st.session_state.get('button_failed', False):
    st.warning("⚠️ Primary navigation failed. Please use the sidebar navigation as backup:")
    st.markdown("👈 Click the **☰** menu icon (top-left) to open the sidebar, then select **Pages → Diagnostic**")
    
    # Add reset button to try again
    if st.button("🔄 Try Button Again", type="secondary"):
        st.session_state.button_failed = False
        st.rerun()
else:
    st.write("Welcome to OncoScan AI! Click the button above to start your diagnostic analysis.")

st.markdown(
    """
    **How it works:**
    1. Upload a biopsy report image (PNG/JPG/JPEG)
    2. Our AI will extract numerical values using OCR
    3. Get instant cancer risk assessment with explanations
    """
)

st.caption("Prototype — not for clinical use.")
