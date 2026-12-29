// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.workbench.worker

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.IBinder
import android.os.ParcelFileDescriptor
import com.freesilicon.freesched.workbench.IInferenceWorker
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

class IsolatedWorkerClient(private val context: Context) {
    private fun <T> withService(
        serviceClass: Class<*>,
        bindTimeoutSec: Long = 15L,
        block: (IInferenceWorker) -> T,
    ): T {
        val latch = CountDownLatch(1)
        val binderRef = AtomicReference<IInferenceWorker?>()
        val conn = object : ServiceConnection {
            override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
                binderRef.set(IInferenceWorker.Stub.asInterface(service))
                latch.countDown()
            }

            override fun onServiceDisconnected(name: ComponentName?) {
                binderRef.set(null)
            }
        }
        val intent = Intent(context, serviceClass)
        check(context.bindService(intent, conn, Context.BIND_AUTO_CREATE)) {
            "Failed to bind ${serviceClass.simpleName}"
        }
        try {
            check(latch.await(bindTimeoutSec, TimeUnit.SECONDS)) {
                "Timed out binding ${serviceClass.simpleName}"
            }
            val worker = binderRef.get() ?: error("Null binder from ${serviceClass.simpleName}")
            return block(worker)
        } finally {
            try {
                binderRef.get()?.terminateSelf()
            } catch (_: Exception) {
                // Worker may already have exited.
            }
            try {
                context.unbindService(conn)
            } catch (_: Exception) {
                // Ignore unbind errors after worker termination.
            }
            // Give Android process manager a brief beat to tear down the isolated process.
            Thread.sleep(300L)
        }
    }

    fun runInference(
        serviceClass: Class<*>,
        modelPfd: ParcelFileDescriptor,
        requestJson: String,
    ): String = withService(serviceClass) { worker ->
        worker.runInferenceLeg(modelPfd, requestJson)
    }

    fun runNegativeBridgeTest(
        serviceClass: Class<*>,
        testKind: String,
        explicitPath: String,
    ): String = withService(serviceClass) { worker ->
        worker.runNegativeBridgeTest(testKind, explicitPath)
    }
}
