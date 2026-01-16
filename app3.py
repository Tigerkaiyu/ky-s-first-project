import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib.colors import LinearSegmentedColormap

# --- 页面配置 ---
st.set_page_config(page_title="Rice-Seq Analyst V3.0", layout="wide", page_icon="🌾")

# --- 1. 强力数据读取 (保留 V2.4 的稳定性) ---
def load_data_robust(file):
    try:
        if file.name.endswith('.txt'):
            df = pd.read_csv(file, sep='\t', comment='#')
        elif file.name.endswith('.csv'):
            df = pd.read_csv(file, comment='#')
        else:
            df = pd.read_excel(file)

        # 清洗列名
        new_cols = []
        for col in df.columns:
            if col.lower() in ['geneid', 'gene_id', 'id']: 
                new_cols.append('GeneID')
            else:
                name = col.replace('.bam', '').replace('_sorted', '').split('/')[-1]
                if '-GH' in name: name = name.split('-')[-1]
                new_cols.append(name)
        df.columns = new_cols
        
        # 强制数值化
        gene_ids = df['GeneID']
        df_numeric = df.drop(columns=['GeneID']).apply(pd.to_numeric, errors='coerce')
        df_numeric = df_numeric.dropna(axis=1, how='all') # 删掉非数字列
        df_final = pd.concat([gene_ids, df_numeric], axis=1).dropna()
        
        return df_final
    except Exception as e:
        st.error(f"数据读取失败: {str(e)}")
        return None

# --- 2. 核心分析逻辑 ---
@st.cache_data
def run_full_analysis(df, group1, group2):
    # 提取数据
    data = df[group1 + group2].astype(float)
    
    # 1. 过滤 (Sum > 10)
    mask = data.sum(axis=1) > 10
    data = data[mask]
    valid_genes = df.loc[mask, 'GeneID'].values
    
    # 2. CPM 归一化
    cpm = (data / data.sum(axis=0)) * 1e6
    
    # 3. Log2 转化 (用于计算 FC)
    log2_data = np.log2(cpm + 1)
    
    # 4. 计算差异 (T-test)
    results = []
    g1_vals = log2_data[group1].values
    g2_vals = log2_data[group2].values
    
    # 为了显示 BaseMean (MA Plot 需要)，我们需要 Log2 以前的均值
    base_means = cpm.mean(axis=1).values
    
    for i in range(len(data)):
        v1 = g1_vals[i]
        v2 = g2_vals[i]
        
        # Log2FC
        lfc = v2.mean() - v1.mean()
        
        # T-test (处理方差为0的情况)
        if np.var(v1) < 1e-9 and np.var(v2) < 1e-9:
            p_val = 1.0
        else:
            _, p_val = stats.ttest_ind(v1, v2, equal_var=False)
            
        results.append({
            'GeneID': valid_genes[i],
            'BaseMean': base_means[i], # 丰度
            'log2FC': lfc,
            'pvalue': p_val
        })
        
    res_df = pd.DataFrame(results)
    
    # 5. P值修正：防止显示为 0
    # 如果 P值 小于 1e-300 (Python浮点极限)，替换为 1e-300，避免 Log 报错
    res_df['pvalue'] = res_df['pvalue'].replace(0, 1e-300)
    res_df['-logP'] = -np.log10(res_df['pvalue'])
    
    # 将原始表达数据合并回来，方便画热图
    # 这里我们只合并 log2_data 用于展示
    final_df = pd.concat([res_df, pd.DataFrame(log2_data, index=res_df.index)], axis=1)
    
    return final_df

# --- 3. UI 主界面 ---
st.title("🌾 Rice-Seq Analyst V3.0 (全能图表版)")

with st.sidebar:
    st.header("参数设置")
    uploaded_file = st.file_uploader("上传数据 (all_samples_counts.txt)", type=['txt','csv','xlsx'])
    p_cutoff = st.number_input("P-value 阈值", 0.05, format="%.3f")
    fc_cutoff = st.number_input("Log2 FC 阈值", 1.0)

if uploaded_file:
    raw_df = load_data_robust(uploaded_file)
    
    if raw_df is not None:
        st.success("✅ 数据加载成功")
        
        samples = [c for c in raw_df.columns if c != 'GeneID']
        c1, c2 = st.columns(2)
        g1 = c1.multiselect("对照组 (CK)", samples)
        g2 = c2.multiselect("处理组 (Treat)", samples)
        
        if st.button("🚀 生成全套图表"):
            if not g1 or not g2:
                st.error("请完善分组！")
            else:
                with st.spinner("正在进行多维度分析..."):
                    res = run_full_analysis(raw_df, g1, g2)
                    
                    # 标记显著性
                    res['Sig'] = 'No'
                    res.loc[(res['pvalue'] < p_cutoff) & (res['log2FC'] > fc_cutoff), 'Sig'] = 'Up'
                    res.loc[(res['pvalue'] < p_cutoff) & (res['log2FC'] < -fc_cutoff), 'Sig'] = 'Down'
                    
                    # 关键统计
                    n_up = len(res[res['Sig'] == 'Up'])
                    n_down = len(res[res['Sig'] == 'Down'])
                    
                    st.divider()
                    k1, k2, k3 = st.columns(3)
                    k1.metric("分析基因总数", len(res))
                    k2.metric("上调基因 (Up)", n_up, delta="Red")
                    k3.metric("下调基因 (Down)", n_down, delta="-Blue")
                    
                    # === 多标签页图表展示 ===
                    tab1, tab2, tab3, tab4 = st.tabs(["🌋 火山图", "🔥 表达热图", "📉 MA 图", "📋 详细数据"])
                    
                    # Tab 1: 火山图
                    with tab1:
                        st.subheader("Volcano Plot")
                        fig1, ax1 = plt.subplots(figsize=(8, 6))
                        sns.scatterplot(data=res, x='log2FC', y='-logP', hue='Sig',
                                        palette={'Up':'#d62728', 'Down':'#1f77b4', 'No':'#c7c7c7'},
                                        alpha=0.7, linewidth=0, ax=ax1)
                        ax1.axhline(-np.log10(p_cutoff), ls='--', c='grey', alpha=0.5)
                        ax1.axvline(fc_cutoff, ls='--', c='grey', alpha=0.5)
                        ax1.axvline(-fc_cutoff, ls='--', c='grey', alpha=0.5)
                        st.pyplot(fig1)

                    # Tab 2: 热图 (Top 20 差异基因)
                    with tab2:
                        st.subheader("Top 20 显著基因热图 (Z-score normalized)")
                        # 取出最显著的20个
                        top_genes = res.sort_values('pvalue').head(20)
                        
                        if len(top_genes) > 0:
                            # 提取表达量数据
                            heatmap_data = top_genes[g1 + g2]
                            heatmap_index = top_genes['GeneID'].values
                            
                            # Z-score 标准化：(x - mean) / std
                            # axis=1 对行标准化
                            heatmap_norm = heatmap_data.apply(lambda x: (x - x.mean()) / x.std(), axis=1)
                            
                            fig2, ax2 = plt.subplots(figsize=(8, 10))
                            sns.heatmap(heatmap_norm, 
                                        yticklabels=heatmap_index,
                                        xticklabels=True,
                                        cmap="vlag", center=0, 
                                        annot=False, cbar_kws={'label': 'Z-Score'}, ax=ax2)
                            plt.xticks(rotation=45)
                            st.pyplot(fig2)
                        else:
                            st.warning("没有找到显著差异基因，无法绘制热图")

                    # Tab 3: MA Plot
                    with tab3:
                        st.subheader("MA Plot (Log2FC vs Mean Expression)")
                        st.caption("X轴是基因平均丰度(Log10 CPM)，Y轴是差异倍数(Log2FC)")
                        
                        fig3, ax3 = plt.subplots(figsize=(8, 6))
                        # 为了画图好看，X轴取 log10
                        res['log10BaseMean'] = np.log10(res['BaseMean'] + 1)
                        
                        sns.scatterplot(data=res, x='log10BaseMean', y='log2FC', hue='Sig',
                                        palette={'Up':'#d62728', 'Down':'#1f77b4', 'No':'#c7c7c7'},
                                        alpha=0.6, linewidth=0, ax=ax3)
                        ax3.axhline(0, c='black', ls='-', alpha=0.5)
                        st.pyplot(fig3)

                    # Tab 4: 数据表 (格式化显示)
                    with tab4:
                        st.subheader("完整结果表")
                        # 格式化显示：P值用科学计数法
                        display_df = res[['GeneID', 'BaseMean', 'log2FC', 'pvalue', 'Sig']].copy()
                        
                        st.dataframe(
                            display_df,
                            column_config={
                                "pvalue": st.column_config.NumberColumn(
                                    "P-value",
                                    format="%.2e"  # 科学计数法 1.23e-04
                                ),
                                "log2FC": st.column_config.NumberColumn(
                                    "Log2 FoldChange",
                                    format="%.2f"
                                ),
                                "BaseMean": st.column_config.NumberColumn(
                                    "Mean Expr (CPM)",
                                    format="%.1f"
                                )
                            },
                            hide_index=True
                        )
                        
                        csv = res.to_csv(index=False).encode('utf-8')
                        st.download_button("📥 下载结果", csv, "RiceSeq_Analysis.csv", "text/csv")

else:
    st.info("👈 请在左侧上传 counts.txt 文件")