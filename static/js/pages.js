/* ===== DASHBOARD ===== */
async function loadDashboard(){
  const d=await api('/api/dashboard');if(!d)return;appData=d;
  document.getElementById('kpi-revenue').textContent=fmt$(d.total_revenue);
  document.getElementById('kpi-demand').textContent=d.avg_demand;
  document.getElementById('kpi-model').textContent=d.best_model;
  document.getElementById('kpi-alerts').textContent=d.alert_count;
  // Populate selects for forecast/whatif
  ['f-category','wi-category'].forEach(id=>populateSelect(id,d.categories||[]));
  ['f-subcategory','wi-subcategory'].forEach(id=>populateSelect(id,d.sub_categories||[]));
  ['f-region','wi-region'].forEach(id=>populateSelect(id,d.regions||[]));
  ['f-segment','wi-segment'].forEach(id=>populateSelect(id,d.segments||[]));
  // Monthly trend
  const ml=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  makeChart('monthlyTrendChart','line',{labels:ml.slice(0,d.monthly_trend.months.length),datasets:[{label:'Total Quantity',data:d.monthly_trend.total_qty,borderColor:COLORS.accent,backgroundColor:'rgba(6,214,160,0.08)',fill:true,tension:.4,borderWidth:2,pointRadius:4,pointBackgroundColor:COLORS.accent},{label:'Avg Quantity',data:d.monthly_trend.avg_qty,borderColor:COLORS.accent4,borderWidth:2,tension:.4,pointRadius:3,borderDash:[5,5]}]});
  // Category pie
  makeChart('categoryPieChart','doughnut',{labels:d.category_dist.labels,datasets:[{data:d.category_dist.values,backgroundColor:getCatColors(d.category_dist.labels),borderWidth:0,hoverOffset:8}]},{cutout:'55%'});
  // Regional bar
  makeChart('regionalBarChart','bar',{labels:d.region_dist.labels,datasets:[{label:'Total Demand',data:d.region_dist.values,backgroundColor:PALETTE.slice(0,4).map(c=>c+'cc'),borderColor:PALETTE.slice(0,4),borderWidth:2,borderRadius:8}]});
  // Alerts
  const al=document.getElementById('dashAlerts');
  if(al){al.innerHTML=d.top_alerts.length?d.top_alerts.map(a=>`<div class="alert-card warning" style="padding:12px"><div class="alert-icon">⚠️</div><div><div class="alert-title">${a.category} — ${a.region}</div><div class="alert-msg">Volume: ${a.quantity} units at $${a.price.toFixed(0)}</div></div></div>`).join(''):'<p style="color:var(--text2);padding:20px;text-align:center">✅ No anomalies detected</p>';}
}

/* ===== ANALYTICS (EDA) ===== */
async function loadAnalytics(){
  const d=await api('/api/eda');if(!d)return;
  const ml=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  // Monthly
  makeChart('edaMonthlyChart','bar',{labels:ml.slice(0,d.monthly.months.length),datasets:[{label:'Total Sales',data:d.monthly.total,backgroundColor:'rgba(6,214,160,0.6)',borderRadius:6},{label:'Avg Sales',data:d.monthly.avg,backgroundColor:'rgba(17,138,178,0.6)',borderRadius:6}]},{plugins:{legend:{labels:{color:'#94a3b8'}}}});
  // Category
  makeChart('edaCategoryChart','bar',{labels:d.category_labels,datasets:[{label:'Total Volume',data:d.category_total_qty,backgroundColor:getCatColors(d.category_labels).map(c=>c+'bb'),borderColor:getCatColors(d.category_labels),borderWidth:2,borderRadius:8}]});
  // Discount
  makeChart('edaDiscountChart','line',{labels:d.discount_impact.bins,datasets:[{label:'Avg Quantity',data:d.discount_impact.avg_qty,borderColor:COLORS.accent3,backgroundColor:'rgba(239,71,111,0.1)',fill:true,tension:.4,borderWidth:2,pointRadius:4,pointBackgroundColor:COLORS.accent3}]},{scales:{x:{ticks:{maxRotation:45,font:{size:9}}}}});
  // Price
  makeChart('edaPriceChart','line',{labels:d.price_demand.bins,datasets:[{label:'Avg Demand',data:d.price_demand.avg_qty,borderColor:COLORS.accent2,backgroundColor:'rgba(17,138,178,0.1)',fill:true,tension:.4,borderWidth:2,pointRadius:3}]},{scales:{x:{ticks:{maxRotation:45,font:{size:8}}}}});
  // Heatmap (rendered as colored table via chart)
  renderHeatmap(d.correlation);
  // Regional
  makeChart('edaRegionalChart','polarArea',{labels:d.region.labels,datasets:[{data:d.region.total,backgroundColor:PALETTE.slice(0,4).map(c=>c+'88'),borderColor:PALETTE.slice(0,4),borderWidth:2}]});
  // Segment
  makeChart('edaSegmentChart','doughnut',{labels:d.segment.labels,datasets:[{data:d.segment.total,backgroundColor:['#06d6a0cc','#3b82f6cc','#ef476fcc'],borderWidth:0,hoverOffset:8}]},{cutout:'50%'});
  // Yearly
  makeChart('edaYearlyChart','bar',{labels:d.yearly.years.map(String),datasets:[{label:'Total',data:d.yearly.total,backgroundColor:'rgba(155,93,229,0.6)',borderRadius:8}]});
}

function renderHeatmap(corr){
  const canvas=document.getElementById('edaHeatmapChart');if(!canvas)return;
  const ctx=canvas.getContext('2d');
  const labels=corr.labels;const matrix=corr.matrix;const n=labels.length;
  canvas.width=canvas.parentElement.clientWidth-48;canvas.height=Math.max(300,n*42+60);
  const w=canvas.width,h=canvas.height;
  const cellW=(w-100)/n,cellH=(h-60)/n;
  const offX=90,offY=10;
  ctx.clearRect(0,0,w,h);
  ctx.font='11px Inter';ctx.textAlign='right';ctx.textBaseline='middle';
  for(let i=0;i<n;i++){
    ctx.fillStyle='#94a3b8';ctx.fillText(labels[i],offX-8,offY+i*cellH+cellH/2);
    ctx.save();ctx.translate(offX+i*cellW+cellW/2,offY+n*cellH+14);ctx.rotate(-0.5);ctx.textAlign='right';ctx.fillText(labels[i],0,0);ctx.restore();
    for(let j=0;j<n;j++){
      const v=matrix[i][j];
      const r=v>0?Math.round(6+v*208):Math.round(239-v*100);
      const g=v>0?Math.round(214-v*80):Math.round(71+v*50);
      const b=v>0?Math.round(160-v*60):Math.round(111+v*50);
      ctx.fillStyle=`rgb(${r},${g},${b})`;
      ctx.beginPath();ctx.roundRect(offX+j*cellW+2,offY+i*cellH+2,cellW-4,cellH-4,4);ctx.fill();
      ctx.fillStyle=Math.abs(v)>0.5?'#fff':'#cbd5e1';ctx.textAlign='center';ctx.textBaseline='middle';
      ctx.fillText(v.toFixed(2),offX+j*cellW+cellW/2,offY+i*cellH+cellH/2);
    }
  }
}

/* ===== MODELS ===== */
async function loadModels(){
  const d=await api('/api/models');if(!d)return;
  document.getElementById('bestModelBanner').innerHTML=`🏆 Best Performing Model: <span class="gradient-text">${d.best}</span> — Selected automatically based on highest R² score`;
  const tb=document.getElementById('modelTableBody');
  tb.innerHTML=d.models.map(m=>{
    const isBest=m.name===d.best;
    const statusHTML=isBest?'<span style="color:#06d6a0;font-weight:700">🏆 Best</span>':'<span style="color:#94a3b8">Active</span>';
    return `<tr style="${isBest?'background:rgba(6,214,160,0.06)':''}"><td style="font-weight:700">${m.name}</td><td style="color:${m.r2>0.95?'#06d6a0':m.r2>0.9?'#ffd166':'#ef476f'};font-weight:700">${m.r2}</td><td>${m.mae}</td><td>${m.rmse}</td><td>${statusHTML}</td></tr>`;
  }).join('');
  // R2 chart
  makeChart('modelR2Chart','bar',{labels:d.models.map(m=>m.name),datasets:[{label:'R² Score',data:d.models.map(m=>m.r2),backgroundColor:d.models.map(m=>m.name===d.best?'rgba(6,214,160,0.8)':'rgba(17,138,178,0.5)'),borderColor:d.models.map(m=>m.name===d.best?'#06d6a0':'#118ab2'),borderWidth:2,borderRadius:8}]},{scales:{y:{min:Math.min(...d.models.map(m=>m.r2))-0.05,max:1}}});
  // Error chart
  makeChart('modelErrorChart','bar',{labels:d.models.map(m=>m.name),datasets:[{label:'MAE',data:d.models.map(m=>m.mae),backgroundColor:'rgba(239,71,111,0.6)',borderRadius:6},{label:'RMSE',data:d.models.map(m=>m.rmse),backgroundColor:'rgba(255,209,102,0.6)',borderRadius:6}]});
}

/* ===== FORECAST ===== */
async function runForecast(){
  const body={category:document.getElementById('f-category').value,sub_category:document.getElementById('f-subcategory').value,region:document.getElementById('f-region').value,segment:document.getElementById('f-segment').value,month:+document.getElementById('f-month').value,year:+document.getElementById('f-year').value,price:+document.getElementById('f-price').value,discount:+document.getElementById('f-discount').value,lag_1:+document.getElementById('f-lag').value,rolling_mean:+document.getElementById('f-rolling').value};
  const d=await api('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  if(!d)return;
  document.getElementById('forecastResult').style.display='block';
  document.getElementById('gaugeContainer').style.display='block';
  document.getElementById('forecastValue').textContent=Math.round(d.predicted_demand);
  document.getElementById('confidenceVal').textContent=d.confidence.toFixed(1)+'%';
  document.getElementById('confidenceFill').style.width=d.confidence+'%';
  document.getElementById('trendVal').textContent=d.trend;
  document.getElementById('catAvgVal').textContent=d.category_avg+' units';
  // Gauge
  const pct=Math.min(100,Math.max(0,d.predicted_demand/400*100));
  makeChart('gaugeChart','doughnut',{labels:['Demand',''],datasets:[{data:[pct,100-pct],backgroundColor:['rgba(6,214,160,0.8)','rgba(255,255,255,0.05)'],borderWidth:0}]},{cutout:'75%',rotation:-90,circumference:180,plugins:{legend:{display:false}},animation:{animateRotate:true}});
}

/* ===== WHAT-IF ===== */
async function runWhatIf(){
  const body={category:document.getElementById('wi-category').value,sub_category:document.getElementById('wi-subcategory').value,region:document.getElementById('wi-region').value,segment:document.getElementById('wi-segment').value,price:+document.getElementById('wi-price').value,discount:+document.getElementById('wi-discount').value,month:+document.getElementById('wi-month').value,year:2024,lag_1:50,rolling_mean:55};
  const d=await api('/api/whatif',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  if(!d)return;
  document.getElementById('whatifDemandCard').style.display='block';
  document.getElementById('wiBaseDemand').textContent=Math.round(d.base_demand);
  document.getElementById('wiSimDemand').textContent=Math.round(d.base_demand);
  // Price sensitivity
  makeChart('wiPriceChart','line',{labels:d.price_sensitivity.map(s=>s.label),datasets:[{label:'Predicted Demand',data:d.price_sensitivity.map(s=>s.demand),borderColor:COLORS.accent,backgroundColor:'rgba(6,214,160,0.1)',fill:true,tension:.4,borderWidth:3,pointRadius:5,pointBackgroundColor:COLORS.accent}]});
  // Discount sensitivity
  makeChart('wiDiscountChart','line',{labels:d.discount_sensitivity.map(s=>Math.round(s.discount*100)+'%'),datasets:[{label:'Predicted Demand',data:d.discount_sensitivity.map(s=>s.demand),borderColor:COLORS.accent4,backgroundColor:'rgba(255,209,102,0.1)',fill:true,tension:.4,borderWidth:3,pointRadius:5,pointBackgroundColor:COLORS.accent4}]});
  // Monthly
  const ml=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  makeChart('wiMonthChart','bar',{labels:ml,datasets:[{label:'Demand by Month',data:d.month_sensitivity.map(s=>s.demand),backgroundColor:d.month_sensitivity.map((_,i)=>PALETTE[i%PALETTE.length]+'aa'),borderRadius:8}]});
}

/* ===== ALERTS ===== */
async function loadAlerts(){
  const d=await api('/api/alerts');if(!d)return;
  const alerts=d.alerts||[];
  const crit=alerts.filter(a=>a.type==='critical').length;
  const warn=alerts.filter(a=>a.type==='warning').length;
  const info=alerts.filter(a=>a.type==='info').length;
  document.getElementById('alertsSummary').innerHTML=`
    <div class="alert-summary-card" style="border-left:4px solid #ef476f"><div class="count" style="color:#ef476f">${crit}</div><div style="color:var(--text2);font-size:.85rem">Critical</div></div>
    <div class="alert-summary-card" style="border-left:4px solid #ffd166"><div class="count" style="color:#ffd166">${warn}</div><div style="color:var(--text2);font-size:.85rem">Warnings</div></div>
    <div class="alert-summary-card" style="border-left:4px solid #118ab2"><div class="count" style="color:#118ab2">${info}</div><div style="color:var(--text2);font-size:.85rem">Info</div></div>`;
  document.getElementById('alertsGrid').innerHTML=alerts.map((a,i)=>`<div class="alert-card ${a.type}" style="animation-delay:${i*0.1}s"><div class="alert-icon">${a.icon}</div><div><div class="alert-title">${a.title}</div><div class="alert-msg">${a.message}</div></div></div>`).join('')||'<p style="color:var(--text2);text-align:center;grid-column:span 2;padding:40px">✅ No active alerts</p>';
}

/* ===== MONITOR & RETRAIN ===== */
async function loadMonitor(){
  const d=await api('/api/monitor');if(!d||!d.monitoring)return;
  document.getElementById('monitorCards').innerHTML=d.monitoring.map(m=>`
    <div class="monitor-card"><h4>${m.name}</h4>
    <div class="metric-row"><span class="metric-label">Original R²</span><span class="metric-val">${m.original_r2||'—'}</span></div>
    <div class="metric-row"><span class="metric-label">Current R²</span><span class="metric-val" style="color:${(m.current_r2||0)>0.95?'#06d6a0':'#ffd166'}">${m.current_r2||'—'}</span></div>
    <div class="metric-row"><span class="metric-label">Drift</span><span class="metric-val">${m.drift||'—'}</span></div>
    <div class="metric-row"><span class="metric-label">MAE</span><span class="metric-val">${m.mae||'—'}</span></div>
    <div class="metric-row"><span class="metric-label">RMSE</span><span class="metric-val">${m.rmse||'—'}</span></div>
    <span class="monitor-status ${m.status}">${m.status}</span></div>`).join('');
}

async function retrainModels(){
  const btn=document.getElementById('retrainBtn');
  btn.disabled=true;btn.innerHTML='<span class="loading-spinner"></span> Retraining...';
  const d=await api('/api/retrain',{method:'POST'});
  btn.disabled=false;btn.innerHTML='🔄 Retrain All Models';
  const res=document.getElementById('retrainResult');res.style.display='block';
  if(d&&d.status==='success'){
    res.innerHTML='<h4 style="color:#06d6a0;margin-bottom:12px">✅ Retraining Complete</h4>'+
      d.comparison.map(c=>`<div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid var(--border)"><span>${c.name}</span><span>R²: ${c.old_r2} → <strong style="color:#06d6a0">${c.new_r2}</strong> (${c.improvement>0?'+':''}${c.improvement}%)</span></div>`).join('');
    loadMonitor();
  }else{res.innerHTML='<p style="color:#ef476f">❌ Retraining failed. Check server logs.</p>';}
}

/* ===== UPLOAD ===== */
async function uploadFile(file){
  const fd=new FormData();fd.append('file',file);
  const prev=document.getElementById('uploadPreview');prev.style.display='block';
  prev.innerHTML='<div class="loading-spinner"></div> Uploading...';
  const d=await api('/api/upload',{method:'POST',body:fd});
  if(d&&d.status==='success'){
    prev.innerHTML=`<div style="background:rgba(6,214,160,0.1);border:1px solid rgba(6,214,160,0.3);border-radius:var(--radius);padding:20px;margin-bottom:20px"><h4 style="color:#06d6a0">✅ Upload Successful — Data Appended</h4><p style="margin:8px 0"><strong>${d.rows_added}</strong> new rows added to dataset</p><p style="margin:4px 0;color:var(--text2)">${d.duplicates_skipped} duplicate rows skipped</p><p style="margin:4px 0;color:var(--text2)">Previous: ${d.previous_rows} rows → Now: <strong style="color:var(--accent)">${d.total_rows} rows</strong></p></div>`;
    loadDataPreview();
  }else{prev.innerHTML=`<div style="background:rgba(239,71,111,0.1);border:1px solid rgba(239,71,111,0.3);border-radius:var(--radius);padding:20px"><h4 style="color:#ef476f">❌ Error</h4><p>${d?.error||'Upload failed'}</p></div>`;}
}

async function loadDataPreview(){
  const d=await api('/api/data/preview');if(!d)return;
  const el=document.getElementById('currentDataPreview');
  if(!el)return;
  const cols=d.columns||[];const rows=d.preview||[];
  el.innerHTML=`<p style="color:var(--text2);margin-bottom:12px">${d.rows} rows × ${cols.length} columns</p>
    <div style="overflow-x:auto"><table class="data-table"><thead><tr>${cols.map(c=>`<th>${c}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(r=>`<tr>${cols.map(c=>`<td>${r[c]!=null?r[c]:'—'}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
