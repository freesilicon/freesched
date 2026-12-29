// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.workbench;

import android.os.ParcelFileDescriptor;
import com.freesilicon.freesched.workbench.ITokenListener;

interface IInferenceWorker {
    String runInferenceLeg(in ParcelFileDescriptor modelPfd, String requestJson);
    String runStreamingInferenceLeg(in ParcelFileDescriptor modelPfd, String requestJson, ITokenListener listener);
    String runNegativeBridgeTest(String testKind, String explicitPath);
    void cancelActiveRun();
    void terminateSelf();
}
