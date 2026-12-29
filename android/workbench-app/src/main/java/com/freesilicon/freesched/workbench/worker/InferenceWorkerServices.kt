// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.workbench.worker

import android.app.Service
import android.content.Intent
import android.os.IBinder
import android.os.ParcelFileDescriptor
import android.os.Process
import com.freesilicon.freesched.freepvr.FreePvrIcdProvider
import com.freesilicon.freesched.llamacpp.LlamaCppNative
import com.freesilicon.freesched.llamacpp.LlamaCppRuntime
import com.freesilicon.freesched.runtime.BackendId
import com.freesilicon.freesched.runtime.InferenceParams
import com.freesilicon.freesched.workbench.IInferenceWorker
import com.freesilicon.freesched.workbench.ITokenListener
import org.json.JSONArray
import org.json.JSONObject

abstract class BaseInferenceWorkerService(
    private val defaultBackend: BackendId,
    private val processTag: String,
) : Service() {

    private val binder = object : IInferenceWorker.Stub() {
        override fun runInferenceLeg(
            modelPfd: ParcelFileDescriptor,
            requestJson: String,
        ): String = executeLeg(modelPfd, requestJson, null)

        override fun runStreamingInferenceLeg(
            modelPfd: ParcelFileDescriptor,
            requestJson: String,
            listener: ITokenListener?,
        ): String = executeLeg(modelPfd, requestJson, listener)

        override fun cancelActiveRun() {
            LlamaCppNative.nativeRequestCancel()
        }

        private fun executeLeg(
            modelPfd: ParcelFileDescriptor,
            requestJson: String,
            listener: ITokenListener?,
        ): String {
            return modelPfd.use { pfd ->
                val req = JSONObject(requestJson)
                val backend = when (req.optString("backend", defaultBackend.wireId)) {
                    BackendId.CPU.wireId -> BackendId.CPU
                    BackendId.STOCK_VULKAN.wireId -> BackendId.STOCK_VULKAN
                    BackendId.FREEPVR.wireId -> BackendId.FREEPVR
                    else -> defaultBackend
                }
                val explicitPath = when (backend) {
                    BackendId.FREEPVR -> FreePvrIcdProvider.resolveLoadIdentifier(this@BaseInferenceWorkerService)
                    else -> null
                }
                val defaultFlashAttn = backend != BackendId.STOCK_VULKAN
                val params = InferenceParams(
                    prompt = req.getString("prompt"),
                    promptId = req.getString("prompt_id"),
                    maxTokens = req.optInt("max_tokens", 32),
                    contextLength = req.optInt("context_length", 512),
                    threads = req.optInt("threads", 4),
                    seed = req.optInt("seed", 42),
                    temperature = req.optDouble("temperature", 0.0),
                    topK = req.optInt("top_k", 1),
                    topP = req.optDouble("top_p", 1.0),
                    gpuLayers = req.optInt("gpu_layers", if (backend == BackendId.CPU) 0 else 999),
                    useMmap = req.optBoolean("use_mmap", true),
                    flashAttnEnabled = req.optBoolean("flash_attn_enabled", defaultFlashAttn),
                    disableVulkanF16 = req.optBoolean("disable_vulkan_f16", false),
                )

                val runtime = LlamaCppRuntime(applicationInfo.nativeLibraryDir)
                val res = runtime.runGreedy(
                    modelFd = pfd.fd,
                    backend = backend,
                    explicitDriverPath = explicitPath,
                    params = params,
                    onToken = listener?.let { cb ->
                        { piece ->
                            try {
                                cb.onToken(piece)
                            } catch (_: Exception) {
                                // Caller disconnected; keep worker resilient.
                            }
                        }
                    },
                )

                JSONObject().apply {
                    put("pid", Process.myPid())
                    put("process_tag", processTag)
                    put("ok", res.ok)
                    put("actual_backend", res.actualBackend.wireId)
                    put("failure_code", res.failureCode.wireId)
                    put("failure_reason", res.failureReason ?: JSONObject.NULL)
                    put("output_text", res.outputText)
                    put("output_sha256", res.outputSha256 ?: JSONObject.NULL)
                    put("token_ids", JSONArray(res.tokenIds))
                    put("prompt_tokens", res.promptTokens)
                    put("generated_tokens", res.generatedTokens)
                    put("gpu_layers_requested", res.gpuLayersRequested)
                    put("gpu_layers_offloaded", res.gpuLayersOffloaded)
                    put("mmap_used", res.mmapUsed)
                    put("flash_attn_enabled", params.flashAttnEnabled)
                    put("disable_vulkan_f16", params.disableVulkanF16)
                    put("cpu_variant", LlamaCppNative.nativeGetCpuVariant())
                    put("peak_rss_mib", runtime.lastPeakRssMib)
                    put("sme2_available", runtime.lastSme2Telemetry.sme2Available)
                    put("sme2_active", runtime.lastSme2Telemetry.sme2Active)
                    put("sme2_prefill_dispatches", runtime.lastSme2Telemetry.prefillDispatches)
                    put("sme2_decode_dispatches", runtime.lastSme2Telemetry.decodeDispatches)
                    put("sme2_direct_fallbacks", runtime.lastSme2Telemetry.directFallbacks)
                    put("sme2_packed_tensors", runtime.lastSme2Telemetry.packedTensors)
                    put("sme2_packed_mib", runtime.lastSme2Telemetry.packedBytes / (1024L * 1024L))
                    put("sme2_evicted_mib", runtime.lastSme2Telemetry.evictedBytes / (1024L * 1024L))
                    put("model_load_ms", res.modelLoadMs ?: JSONObject.NULL)
                    put("ttft_ms", res.ttftMs ?: JSONObject.NULL)
                    put("prefill_tps", res.prefillTps ?: JSONObject.NULL)
                    put("decode_tps", res.decodeTps ?: JSONObject.NULL)
                    put("total_wall_ms", res.totalWallMs ?: JSONObject.NULL)
                    put("device_summary", LlamaCppNative.nativeGetDeviceSummary())
                    put("driver", JSONObject().apply {
                        put("loader_mode", res.driver.loaderMode.wireId)
                        put("driver_name", res.driver.driverName)
                        put("driver_info", res.driver.driverInfo)
                        put("device_name", res.driver.deviceName)
                        put("vendor_id", res.driver.vendorId ?: JSONObject.NULL)
                        put("device_id", res.driver.deviceId ?: JSONObject.NULL)
                        put("vulkan_api_version", res.driver.vulkanApiVersion ?: JSONObject.NULL)
                        put("driver_version", res.driver.driverVersion ?: JSONObject.NULL)
                        put("vk_is_freepvr", res.driver.vkIsFreePvr)
                        put("vk_has_ext_memory_dmabuf", res.driver.vkHasExtMemoryDmabuf)
                        put("vk_has_ext_semaphore_fd", res.driver.vkHasExtSemaphoreFd)
                        put("vk_gpu_dispatches", res.bridgeMetrics.vkGpuDispatches)
                        put("vk_queue_submits", res.bridgeMetrics.vkQueueSubmits)
                        put("vk_mock_fallbacks", res.bridgeMetrics.vkMockFallbacks)
                        put("identity_verified", res.driver.identityVerified)
                        put("error_code", res.bridgeMetrics.errorCode.wireId)
                        put("error_detail", res.bridgeMetrics.errorDetail)
                    })
                }.toString()
            }
        }

        override fun runNegativeBridgeTest(testKind: String, explicitPath: String): String {
            val runtime = LlamaCppRuntime(applicationInfo.nativeLibraryDir)
            val snap = when (testKind) {
                "missing_driver" -> {
                    runtime.configureBridge(
                        mode = LlamaCppNative.BRIDGE_MODE_FREEPVR,
                        explicitPath = explicitPath,
                        expectedIdentity = LlamaCppNative.EXPECT_FREEPVR,
                    )
                }
                "wrong_driver" -> {
                    val cfg = runtime.configureBridge(
                        mode = LlamaCppNative.BRIDGE_MODE_EXPLICIT_PATH,
                        explicitPath = explicitPath,
                        expectedIdentity = LlamaCppNative.EXPECT_FREEPVR,
                    )
                    if (cfg.loaded) {
                        LlamaCppNative.nativeInitBackends(applicationInfo.nativeLibraryDir, true, false)
                    }
                    runtime.readBridgeTelemetry()
                }
                else -> runtime.readBridgeTelemetry()
            }

            return JSONObject().apply {
                put("pid", Process.myPid())
                put("process_tag", processTag)
                put("test_kind", testKind)
                put("loaded", snap.loaded)
                put("identity_verified", snap.identityVerified)
                put("identity_mismatch", snap.identityMismatch)
                put("is_freepvr", snap.isFreePvr)
                put("vk_gpu_dispatches", snap.cmdDispatchCount)
                put("error_code", snap.errorCode.wireId)
                put("error_detail", snap.errorDetail)
                put("driver_name", snap.driverName)
            }.toString()
        }

        override fun terminateSelf() {
            Thread {
                Thread.sleep(50L)
                Process.killProcess(Process.myPid())
            }.start()
        }
    }

    override fun onBind(intent: Intent?): IBinder = binder
}

class CpuWorkerService : BaseInferenceWorkerService(BackendId.CPU, ":worker_cpu")
class StockVkWorkerService : BaseInferenceWorkerService(BackendId.STOCK_VULKAN, ":worker_stock")
class FreePvrWorkerService : BaseInferenceWorkerService(BackendId.FREEPVR, ":worker_freepvr")
