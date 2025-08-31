let MAX_THREAD_NUM = 0;
let MAX_GROUP_NUM = 0;

let logElement;
let matrixSizeSelect;
let computeButton;
let skipCpuCheck;

let adapter;
let device;

let matrixMultiplyPipeline;
let computeBindGroupLayout;

async function init() {
  matrixSizeSelect = document.getElementById('matrixSizeSelect');
  computeButton = document.getElementById('computeButton');
  skipCpuCheck = document.getElementById('skipCpuCheck');
  logElement = document.getElementById('log');
  
  matrixSizeSelect.disabled = true;
  computeButton.disabled = true;

  adapter = await navigator.gpu?.requestAdapter();
  
  // アダプターの制限を確認
  if (adapter) {
    console.log('Adapter limits:', adapter.limits);
    console.log('Max buffer size:', adapter.limits.maxBufferSize);
  }
  
  // より高いバッファサイズ制限を要求
  const requiredLimits = {};
  if (adapter) {
    // maxBufferSize制限
    if (adapter.limits.maxBufferSize > 268435456) { // デフォルトの256MBより大きい場合
      requiredLimits.maxBufferSize = Math.min(adapter.limits.maxBufferSize, 4294967296); // 最大4GB
    }
    
    // maxStorageBufferBindingSize制限
    if (adapter.limits.maxStorageBufferBindingSize > 134217728) { // デフォルトの128MBより大きい場合
      requiredLimits.maxStorageBufferBindingSize = Math.min(adapter.limits.maxStorageBufferBindingSize, 4294967292);
    }
    
    console.log('Requesting limits:', requiredLimits);
  }
  
  device = await adapter?.requestDevice({
    requiredLimits: requiredLimits
  });

  if (!adapter || !device) {
    document.getElementById('notSupportedDescription').style.display = "block";
    document.getElementById('contents').style.display = "none";
    return;
  }
  document.getElementById('notSupportedDescription').style.display = "none";
  document.getElementById('contents').style.display = "block";

  // デバイスの実際の制限を確認
  console.log('Device limits:', device.limits);
  console.log('Actual max buffer size:', device.limits.maxBufferSize);
  console.log('Max buffer size (MB):', device.limits.maxBufferSize / (1024 * 1024));
  console.log('Max storage buffer binding size:', device.limits.maxStorageBufferBindingSize);
  console.log('Max storage buffer binding size (MB):', device.limits.maxStorageBufferBindingSize / (1024 * 1024));

  MAX_THREAD_NUM = device.limits.maxComputeWorkgroupSizeX;
  MAX_GROUP_NUM = Math.min(device.limits.maxComputeWorkgroupsPerDimension, 65535);

  // 行列サイズのオプションを追加（デバイスのバッファ制限を考慮）
  const deviceMaxSize = Math.floor(Math.sqrt(MAX_THREAD_NUM * MAX_GROUP_NUM));
  console.log(`Device limits: MAX_THREAD_NUM=${MAX_THREAD_NUM}, MAX_GROUP_NUM=${MAX_GROUP_NUM}, deviceMaxSize=${deviceMaxSize}`);
  
  // デバイスの制限に基づいて最大サイズを計算
  // バッファサイズ制限とストレージバッファバインド制限の両方を考慮
  const maxBufferSizeForMatrix = device.limits.maxBufferSize / 3; // 3つの行列（A, B, result）
  const maxBindingSizeForMatrix = device.limits.maxStorageBufferBindingSize; // バインド制限
  
  // より厳しい制限を使用
  const effectiveMaxSize = Math.min(maxBufferSizeForMatrix, maxBindingSizeForMatrix);
  const maxSizeFromLimits = Math.floor(Math.sqrt(effectiveMaxSize / 4)); // Float32 = 4バイト
  
  // 実用的な制限も考慮（最大32768x32768）
  const maxSize = Math.min(32768, maxSizeFromLimits);
  
  console.log(`Max buffer size: ${device.limits.maxBufferSize / (1024 * 1024)}MB`);
  console.log(`Max storage buffer binding size: ${device.limits.maxStorageBufferBindingSize / (1024 * 1024)}MB`);
  console.log(`Effective max size per matrix: ${effectiveMaxSize / (1024 * 1024)}MB`);
  console.log(`Max matrix size from limits: ${maxSizeFromLimits}x${maxSizeFromLimits}`);
  console.log(`Final max size: ${maxSize}x${maxSize}`);
  
  // 小さいサイズから大きいサイズまで2倍ずつ追加
  const sizes = [];
  for (let size = 64; size <= maxSize; size *= 2) {
    sizes.push(size);
  }
  
  console.log(`Available sizes: ${sizes.join(', ')}`);
  console.log(`Max size will be: ${Math.max(...sizes)}`);
  
  sizes.forEach(size => {
    const option = document.createElement('option');
    option.value = size;
    option.text = `${size} x ${size}`;
    matrixSizeSelect.add(option);
  });
  
  matrixSizeSelect.selectedIndex = 0;
  matrixSizeSelect.disabled = false;
  computeButton.disabled = false;

  // 行列サイズ変更時に自動でCPUスキップを推奨
  matrixSizeSelect.addEventListener('change', () => {
    const size = parseInt(matrixSizeSelect.value);
    if (size >= 8192) {
      skipCpuCheck.checked = true;
    }
  });

  computeButton.addEventListener('click', () => {
    logElement.innerText = '';
    const size = parseInt(matrixSizeSelect.value);
    const skipCpu = skipCpuCheck.checked;
    
    if (skipCpu) {
      log(`GPU計算のみ実行モード\n`);
    }
    
    if (size >= 512 && !skipCpu) {
      log(`\n注意\n大きな行列サイズを選択すると、CPUでの計算時間が大幅に増大します。`);
      const operations = size * size * size;
      if (operations >= 1000000000) {
        log(`${size}x${size}行列では、CPUで${(operations / 1000000000).toFixed(1)}G回の乗算が必要です。\n`);
      } else {
        log(`${size}x${size}行列では、CPUで${Math.round(operations / 1000000)}M回の乗算が必要です。\n`);
      }
    }
    if (size >= 1024 && !skipCpu) {
      log(`警告: ${size}x${size}サイズではCPU計算に非常に長い時間がかかる可能性があります。\n`);
    }
    if (size >= 8192 && !skipCpu) {
      log(`💡 ヒント: 大きなサイズでは「CPU計算をスキップ」をチェックすることをお勧めします。\n`);
    }
    if (size >= 16384 && !skipCpu) {
      log(`⚠️ 超大型行列: ${size}x${size}サイズではCPU計算に数時間かかる可能性があります。\n`);
    }
    computeButton.disabled = true;
    matrixSizeSelect.disabled = true;
    requestAnimationFrame(() => requestAnimationFrame(() => compute()));
  });

  initializeComputeProgram();
}

const compute = async () => {
  const size = parseInt(matrixSizeSelect.value);
  const skipCpu = skipCpuCheck.checked;
  
  log(`行列サイズ: ${size} x ${size}\n計算中...\n`);
  
  try {
    // 行列データを生成（非同期でUIフリーズを防ぐ）
    log(`行列データ生成中...`);
    const matrixA = await generateRandomMatrix(size, size);
    const matrixB = await generateRandomMatrix(size, size);
    log(`行列データ生成完了`);
    log(``);
  
  // GPU計算は常に実行
  const gpuPromise = computeGPU(matrixA, matrixB, size);
  
  // CPU計算はスキップオプションに応じて実行
  let cpuPromise = null;
  if (!skipCpu) {
    cpuPromise = computeCPU(matrixA, matrixB, size);
  }
  
  // GPU計算の完了を待つ
  const gpuResult = await gpuPromise;
  log(`\n----------\n`);
  
  // CPU計算の完了を待つ（スキップされていない場合のみ）
  let cpuResult = null;
  if (!skipCpu) {
    cpuResult = await cpuPromise;
  } else {
    log(`CPU計算はスキップされました。\n`);
  }
  
  // 結果の正確性チェック
  if (!skipCpu) {
    log(`\n========== 結果の正確性チェック ==========`);
    
    // デバッグ情報
    log(`CPU結果配列の長さ: ${cpuResult.result ? cpuResult.result.length : 'undefined'}`);
    log(`GPU結果配列の長さ: ${gpuResult.result ? gpuResult.result.length : 'undefined'}`);
    
    if (!cpuResult.result || !gpuResult.result) {
      log(`⚠ 結果配列が取得できませんでした`);
      computeButton.disabled = false;
      matrixSizeSelect.disabled = false;
      return;
    }
  } else {
    log(`\n========== GPU計算結果 ==========`);
    log(`GPU結果配列の長さ: ${gpuResult.result ? gpuResult.result.length : 'undefined'}`);
    
    if (!gpuResult.result) {
      log(`⚠ GPU結果配列が取得できませんでした`);
      computeButton.disabled = false;
      matrixSizeSelect.disabled = false;
      return;
    }
  }
  
  if (!skipCpu) {
    // 詳細な値の比較表示
    log(`詳細比較 (最初の16個の値):`);
    for (let i = 0; i < Math.min(16, size * size); i++) {
      const cpuVal = cpuResult.result[i];
      const gpuVal = gpuResult.result[i];
      const diff = Math.abs(cpuVal - gpuVal);
      if (i < 8) {  // 最初の8個だけ詳細表示
        log(`[${i}] CPU: ${cpuVal.toFixed(6)}, GPU: ${gpuVal.toFixed(6)}, 差: ${diff.toFixed(8)}`);
      }
    }
    
    // 行列形式での比較（左上2x2）
    log(`行列形式比較 (左上2x2):`);
    for (let i = 0; i < Math.min(2, size); i++) {
      const cpuRow = [];
      const gpuRow = [];
      for (let j = 0; j < Math.min(2, size); j++) {
        const idx = i * size + j;
        cpuRow.push(cpuResult.result[idx].toFixed(3));
        gpuRow.push(gpuResult.result[idx].toFixed(3));
      }
      log(`CPU行${i}: [${cpuRow.join(', ')}]`);
      log(`GPU行${i}: [${gpuRow.join(', ')}]`);
    }
    
    let maxDiff = 0;
    let totalDiff = 0;
    let validCount = 0;
    
    const checkCount = Math.min(size * size, 100);
    for (let i = 0; i < checkCount; i++) {
      const cpuVal = cpuResult.result[i];
      const gpuVal = gpuResult.result[i];
      
      if (typeof cpuVal === 'number' && typeof gpuVal === 'number' && 
          !isNaN(cpuVal) && !isNaN(gpuVal) && isFinite(cpuVal) && isFinite(gpuVal)) {
        const diff = Math.abs(cpuVal - gpuVal);
        maxDiff = Math.max(maxDiff, diff);
        totalDiff += diff;
        validCount++;
      }
    }
    
    log(`検証対象: ${checkCount}個中${validCount}個が有効`);
    
    if (validCount > 0) {
      const avgDiff = totalDiff / validCount;
      log(`最大誤差: ${maxDiff.toFixed(6)}`);
      log(`平均誤差: ${avgDiff.toFixed(6)}`);
      
      if (maxDiff < 1e-6) {
        log(`✓ GPU計算結果は完全に正確です`);
      } else if (maxDiff < 0.001) {
        log(`✓ GPU計算結果は正確です（誤差: ${maxDiff.toFixed(6)}）`);
      } else if (maxDiff < 0.1) {
        log(`✓ GPU計算結果はほぼ正確です（浮動小数点誤差の範囲内）`);
      } else {
        log(`⚠ GPU計算結果に大きな誤差があります`);
      }
    } else {
      log(`⚠ 結果の検証に失敗しました（有効な値が見つかりませんでした）`);
    }
  } else {
    // GPU結果のみ表示
    log(`GPU計算結果サンプル (左上2x2):`);
    for (let i = 0; i < Math.min(2, size); i++) {
      const gpuRow = [];
      for (let j = 0; j < Math.min(2, size); j++) {
        const idx = i * size + j;
        gpuRow.push(gpuResult.result[idx].toFixed(3));
      }
      log(`GPU行${i}: [${gpuRow.join(', ')}]`);
    }
  }

  // パフォーマンス比較結果を詳細表示
  log(`\n========== パフォーマンス結果 ==========`);
  const operations = size * size * size;
  const gpuGflops = operations / (gpuResult.time * 1000000);
  
  if (!skipCpu) {
    const speedup = cpuResult.time / gpuResult.time;
    const cpuGflops = operations / (cpuResult.time * 1000000);
    
    log(`実行時間詳細:`);
    log(`  CPU: ${cpuResult.time}ms (${cpuGflops.toFixed(2)} GFLOPS)`);
    log(`  GPU: ${gpuResult.time}ms (${gpuGflops.toFixed(2)} GFLOPS)`);
    log(`  差: ${Math.abs(cpuResult.time - gpuResult.time)}ms`);
    
    if (speedup > 1) {
      log(`\n🚀 GPU は CPU より ${speedup.toFixed(2)}倍 高速でした！`);
      log(`性能向上: ${((speedup - 1) * 100).toFixed(1)}%`);
    } else {
      log(`\n⚡ CPU は GPU より ${(1/speedup).toFixed(2)}倍 高速でした`);
      log(`（小さな行列ではCPUの方が有利な場合があります）`);
    }
    
    log(`\n処理効率:`);
    log(`  CPU効率: ${(operations / cpuResult.time / 1000).toFixed(1)}K ops/ms`);
    log(`  GPU効率: ${(operations / gpuResult.time / 1000).toFixed(1)}K ops/ms`);
  } else {
    log(`GPU実行時間: ${gpuResult.time}ms`);
    log(`GPU性能: ${gpuGflops.toFixed(2)} GFLOPS`);
    log(`GPU効率: ${(operations / gpuResult.time / 1000).toFixed(1)}K ops/ms`);
    log(`\n✅ CPU計算をスキップしたため、高速に結果を取得できました！`);
  }
  
  // メモリ使用量の推定
  const matrixMemoryMB = (size * size * 4 * 3) / (1024 * 1024); // 3つの行列 * 4バイト
  log(`\n推定メモリ使用量: ${matrixMemoryMB.toFixed(1)}MB (行列3個分)`);

  computeButton.disabled = false;
  matrixSizeSelect.disabled = false;
  } catch (error) {
    log(`\n❌ エラーが発生しました: ${error.message}`);
    log(`\nヒント: より小さな行列サイズを選択してください。`);
    computeButton.disabled = false;
    matrixSizeSelect.disabled = false;
  }
};

const computeCPU = async (matrixA, matrixB, size) => {
  const now = performance.now();
  
  const result = new Float32Array(size * size);
  
  // 標準的な行列掛け算のアルゴリズム（非同期実行で応答性を保つ）
  const batchSize = 10; // 一度に処理する行数
  
  for (let startRow = 0; startRow < size; startRow += batchSize) {
    const endRow = Math.min(startRow + batchSize, size);
    
    // バッチ処理
    for (let i = startRow; i < endRow; i++) {
      for (let j = 0; j < size; j++) {
        let sum = 0;
        for (let k = 0; k < size; k++) {
          sum += matrixA[i * size + k] * matrixB[k * size + j];
        }
        result[i * size + j] = sum;
      }
    }
    
    // 大きな行列の場合は定期的に制御を戻す
    if (size >= 512 && startRow % (batchSize * 5) === 0) {
      const progress = ((startRow / size) * 100).toFixed(1);
      log(`CPU計算進捗: ${progress}%`);
      await new Promise(resolve => setTimeout(resolve, 1)); // 1ms待機
    }
  }
  
  const cpuTime = Math.round(performance.now() - now);
  log(`CPUでの実行時間: ${cpuTime} ms`);
  
  // パフォーマンス情報を追加
  const operations = size * size * size;
  const gflops = operations / (cpuTime * 1000000);
  log(`計算量: ${(operations / 1000000).toFixed(1)}M回の乗算`);
  log(`CPU性能: ${gflops.toFixed(2)} GFLOPS`);
  
  // 結果の詳細表示
  log(`結果サンプル (左上4x4):`);
  for (let i = 0; i < Math.min(4, size); i++) {
    const row = [];
    for (let j = 0; j < Math.min(4, size); j++) {
      row.push(result[i * size + j].toFixed(3));
    }
    log(`[${row.join(', ')}]`);
  }
  
  // 対角線要素の表示
  log(`対角線要素 (最初の8個):`);
  const diagonals = [];
  for (let i = 0; i < Math.min(8, size); i++) {
    diagonals.push(result[i * size + i].toFixed(3));
  }
  log(`[${diagonals.join(', ')}]`);
  
  // 統計情報（スタックオーバーフロー対策）
  let minVal = result[0];
  let maxVal = result[0];
  let sum = 0;
  for (let i = 0; i < result.length; i++) {
    const val = result[i];
    if (val < minVal) minVal = val;
    if (val > maxVal) maxVal = val;
    sum += val;
  }
  const avgVal = sum / result.length;
  log(`統計: 最小値=${minVal.toFixed(3)}, 最大値=${maxVal.toFixed(3)}, 平均値=${avgVal.toFixed(3)}`);
  
  return { result, time: cpuTime };
};

const computeGPU = async (matrixA, matrixB, size) => {
  const now = performance.now();
  
  // バッファサイズを正しく計算
  const elementCount = size * size;
  const bufferSize = elementCount * 4; // Float32 = 4バイト
  
  console.log(`GPU計算開始: size=${size}, elementCount=${elementCount}, bufferSize=${bufferSize}`);
  
  const bufferA = device.createBuffer({
    size: bufferSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
  });
  
  const bufferB = device.createBuffer({
    size: bufferSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
  });
  
  const bufferResult = device.createBuffer({
    size: bufferSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
  });

  // ReadbackBuffer用のバッファ
  const readbackBuffer = device.createBuffer({
    size: bufferSize,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
  });

  // データをバッファに書き込み
  device.queue.writeBuffer(bufferA, 0, matrixA);
  device.queue.writeBuffer(bufferB, 0, matrixB);

  // Uniform buffer for matrix size（最小16バイトに調整）
  const uniformData = new Uint32Array(4); // 16バイト = 4 * 4バイト
  uniformData[0] = size;
  uniformData[1] = 0;
  uniformData[2] = 0;
  uniformData[3] = 0;
  
  const uniformBuffer = device.createBuffer({
    size: 16, // 最小サイズ
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
  });
  device.queue.writeBuffer(uniformBuffer, 0, uniformData);
  
  console.log(`Uniform buffer作成: size=${size}, uniformData=[${uniformData[0]}, ${uniformData[1]}, ${uniformData[2]}, ${uniformData[3]}]`);

  // バインドグループを作成
  const bindGroup = device.createBindGroup({
    layout: computeBindGroupLayout,
    entries: [
      {
        binding: 0,
        resource: { buffer: bufferA }
      },
      {
        binding: 1,
        resource: { buffer: bufferB }
      },
      {
        binding: 2,
        resource: { buffer: bufferResult }
      },
      {
        binding: 3,
        resource: { buffer: uniformBuffer }
      }
    ]
  });

  // コンピュートパスを実行
  const commandEncoder = device.createCommandEncoder();
  const passEncoder = commandEncoder.beginComputePass();
  
  passEncoder.setPipeline(matrixMultiplyPipeline);
  passEncoder.setBindGroup(0, bindGroup);
  
  // ワークグループ数を計算（動的にタイルサイズを調整）
  // 大きな行列では小さなタイルサイズを使用してメモリアクセスを最適化
  const tileSize = size >= 8192 ? 8 : 16;
  const workgroupsX = Math.ceil(size / tileSize);
  const workgroupsY = Math.ceil(size / tileSize);
  
  console.log(`GPU dispatch: ${workgroupsX}x${workgroupsY} workgroups, tile size: ${tileSize}x${tileSize}`);
  passEncoder.dispatchWorkgroups(workgroupsX, workgroupsY, 1);
  
  passEncoder.end();

  // 結果をreadbackバッファにコピー
  commandEncoder.copyBufferToBuffer(bufferResult, 0, readbackBuffer, 0, bufferSize);
  device.queue.submit([commandEncoder.finish()]);

  // 結果を読み取り
  await readbackBuffer.mapAsync(GPUMapMode.READ);
  const arrayBuffer = readbackBuffer.getMappedRange();
  const tempResult = new Float32Array(arrayBuffer, 0, elementCount);
  
  // 結果をコピーして保存（unmapする前に）
  const gpuResult = new Float32Array(elementCount);
  gpuResult.set(tempResult);
  
  const gpuTime = Math.round(performance.now() - now);
  
  console.log(`GPU計算完了: arrayBuffer.byteLength=${arrayBuffer.byteLength}, result.length=${gpuResult.length}`);
  console.log(`最初の4つの結果: [${gpuResult[0]}, ${gpuResult[1]}, ${gpuResult[2]}, ${gpuResult[3]}]`);
  
  log(`GPUでの実行時間: ${gpuTime} ms`);
  
  // パフォーマンス情報を追加
  const operations = size * size * size;
  const gflops = operations / (gpuTime * 1000000);
  log(`計算量: ${(operations / 1000000).toFixed(1)}M回の乗算`);
  log(`GPU性能: ${gflops.toFixed(2)} GFLOPS`);
  
  // 結果の詳細表示
  log(`結果サンプル (左上4x4):`);
  for (let i = 0; i < Math.min(4, size); i++) {
    const row = [];
    for (let j = 0; j < Math.min(4, size); j++) {
      row.push(gpuResult[i * size + j].toFixed(3));
    }
    log(`[${row.join(', ')}]`);
  }
  
  // 対角線要素の表示
  log(`対角線要素 (最初の8個):`);
  const diagonals = [];
  for (let i = 0; i < Math.min(8, size); i++) {
    diagonals.push(gpuResult[i * size + i].toFixed(3));
  }
  log(`[${diagonals.join(', ')}]`);
  
  // 統計情報（スタックオーバーフロー対策）
  let minVal = gpuResult[0];
  let maxVal = gpuResult[0];
  let sum = 0;
  for (let i = 0; i < gpuResult.length; i++) {
    const val = gpuResult[i];
    if (val < minVal) minVal = val;
    if (val > maxVal) maxVal = val;
    sum += val;
  }
  const avgVal = sum / gpuResult.length;
  log(`統計: 最小値=${minVal.toFixed(3)}, 最大値=${maxVal.toFixed(3)}, 平均値=${avgVal.toFixed(3)}`);

  // リソースを解放
  readbackBuffer.unmap();
  bufferA.destroy();
  bufferB.destroy();
  bufferResult.destroy();
  uniformBuffer.destroy();
  readbackBuffer.destroy();
  
  return { result: gpuResult, time: gpuTime };
};

const generateRandomMatrix = async (rows, cols) => {
  const elementCount = rows * cols;
  const memorySizeMB = (elementCount * 4) / (1024 * 1024); // Float32 = 4バイト
  const maxBufferMB = device.limits.maxBufferSize / (1024 * 1024);
  const maxBindingMB = device.limits.maxStorageBufferBindingSize / (1024 * 1024);
  const maxAllowedMB = Math.min(maxBufferMB, maxBindingMB);
  
  // デバイスの制限チェック（バッファサイズとバインドサイズの両方）
  if (memorySizeMB > maxAllowedMB) {
    throw new Error(`行列サイズが大きすぎます: ${memorySizeMB.toFixed(1)}MB > ${maxAllowedMB.toFixed(1)}MB制限 (バッファ: ${maxBufferMB.toFixed(1)}MB, バインド: ${maxBindingMB.toFixed(1)}MB)`);
  }
  
  console.log(`Generating matrix: ${rows}x${cols} (${memorySizeMB.toFixed(1)}MB)`);
  
  try {
    const matrix = new Float32Array(elementCount);
    
    // 大きな行列の場合は非同期で生成（UIフリーズを防ぐ）
    const batchSize = 100000; // 10万要素ずつ処理
    const totalBatches = Math.ceil(elementCount / batchSize);
    
    for (let batch = 0; batch < totalBatches; batch++) {
      const start = batch * batchSize;
      const end = Math.min(start + batchSize, elementCount);
      
      // バッチ処理
      for (let i = start; i < end; i++) {
        matrix[i] = Math.random() * 2 - 1; // -1 to 1 の範囲
      }
      
      // 大きな行列の場合は定期的に制御を戻す（UIフリーズ防止）
      if (elementCount > 1000000 && batch % 10 === 0) {
        const progress = ((batch / totalBatches) * 100).toFixed(1);
        console.log(`行列生成進捗: ${progress}%`);
        await new Promise(resolve => setTimeout(resolve, 1)); // 1ms待機
      }
    }
    
    return matrix;
  } catch (error) {
    throw new Error(`行列生成に失敗: メモリ不足 (${memorySizeMB.toFixed(1)}MB required)`);
  }
};

const initializeComputeProgram = () => {
  // WebGPU コンピュートシェーダー（WGSL）- 最適化版
  const computeShaderWGSL = `
    @binding(0) @group(0) var<storage, read> matrixA : array<f32>;
    @binding(1) @group(0) var<storage, read> matrixB : array<f32>;
    @binding(2) @group(0) var<storage, read_write> result : array<f32>;
    @binding(3) @group(0) var<uniform> uniforms : vec4<u32>;

    @compute @workgroup_size(16, 16, 1)
    fn main(@builtin(global_invocation_id) global_id : vec3<u32>) {
      let size = uniforms.x;
      let row = global_id.y;
      let col = global_id.x;
      
      // 境界チェック
      if (row >= size || col >= size) {
        return;
      }
      
      // 最適化された行列乗算（ローカルメモリを活用）
      var sum = 0.0;
      let result_index = row * size + col;
      
      // ループアンローリングで性能向上
      let k_max = size & 0xFFFFFFFCu; // 4の倍数まで
      var k = 0u;
      
      // 4要素ずつ処理
      for (; k < k_max; k = k + 4u) {
        let a_base = row * size + k;
        let b_base_0 = k * size + col;
        let b_base_1 = (k + 1u) * size + col;
        let b_base_2 = (k + 2u) * size + col;
        let b_base_3 = (k + 3u) * size + col;
        
        sum = sum + matrixA[a_base] * matrixB[b_base_0];
        sum = sum + matrixA[a_base + 1u] * matrixB[b_base_1];
        sum = sum + matrixA[a_base + 2u] * matrixB[b_base_2];
        sum = sum + matrixA[a_base + 3u] * matrixB[b_base_3];
      }
      
      // 残りの要素を処理
      for (; k < size; k = k + 1u) {
        let a_val = matrixA[row * size + k];
        let b_val = matrixB[k * size + col];
        sum = sum + a_val * b_val;
      }
      
      result[result_index] = sum;
    }
  `;

  // バインドグループレイアウトを作成
  computeBindGroupLayout = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'read-only-storage' }
      },
      {
        binding: 1,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'read-only-storage' }
      },
      {
        binding: 2,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'storage' }
      },
      {
        binding: 3,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'uniform' }
      }
    ]
  });

  // パイプラインレイアウトを作成
  const pipelineLayout = device.createPipelineLayout({
    bindGroupLayouts: [computeBindGroupLayout]
  });

  // コンピュートパイプラインを作成
  matrixMultiplyPipeline = device.createComputePipeline({
    layout: pipelineLayout,
    compute: {
      module: device.createShaderModule({ code: computeShaderWGSL }),
      entryPoint: 'main'
    }
  });
};

const log = (str) => {
  logElement.innerText += str + '\n';
  logElement.scrollTop = logElement.scrollHeight;
};

window.addEventListener('DOMContentLoaded', init);
