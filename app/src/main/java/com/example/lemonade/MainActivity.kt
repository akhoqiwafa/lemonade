package com.example.lemonade

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.lemonade.ui.theme.LemonadeTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            LemonadeTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background
                ) {
                    LemonadeApp()
                }
            }
        }
    }
}

    @Composable
    fun LemonadeApp() {

        // state utama
        var currentStep by remember { mutableStateOf(1) }

        // untuk step lemon (klik beberapa kali)
        var squeezeCount by remember { mutableStateOf(0) }
        var squeezeTarget by remember { mutableStateOf((2..4).random()) }

        val imageRes = when (currentStep) {
            1 -> R.drawable.lemon_tree
            2 -> R.drawable.lemon_squeeze
            3 -> R.drawable.lemon_drink
            else -> R.drawable.lemon_restart
        }

        val textRes = when (currentStep) {
            1 -> "Tap the lemon tree to select a lemon"
            2 -> "Keep tapping the lemon to squeeze it"
            3 -> "Tap the lemonade to drink it"
            else -> "Tap the empty glass to start again"
        }

        Column(
            modifier = Modifier.fillMaxSize(),
            verticalArrangement = Arrangement.Center,
            horizontalAlignment = Alignment.CenterHorizontally
        ) {

            Image(
                painter = painterResource(id = imageRes),
                contentDescription = null,
                modifier = Modifier
                    .size(200.dp)
                    .border(BorderStroke(2.dp, MaterialTheme.colorScheme.primary))
                    .clickable {

                        when (currentStep) {

                            // step 1 → pohon
                            1 -> {
                                currentStep = 2
                                squeezeTarget = (2..4).random()
                                squeezeCount = 0
                            }

                            // step 2 → lemon (harus klik beberapa kali)
                            2 -> {
                                squeezeCount++
                                if (squeezeCount >= squeezeTarget) {
                                    currentStep = 3
                                }
                            }

                            // step 3 → minum
                            3 -> {
                                currentStep = 4
                            }

                            // step 4 → reset
                            4 -> {
                                currentStep = 1
                            }
                        }
                    }
            )

            Spacer(modifier = Modifier.height(16.dp))

            Text(
                text = textRes,
                fontSize = 18.sp
            )
        }
    }
