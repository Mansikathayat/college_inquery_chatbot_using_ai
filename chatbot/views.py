import json
from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.views.decorators.http import require_POST
from .ai_engine import get_response


def signup_view(request):
    if request.user.is_authenticated:
        return redirect('chat')
    error = None
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "").strip()
        confirm  = request.POST.get("confirm", "").strip()
        if not username or not password:
            error = "All fields are required."
        elif password != confirm:
            error = "Passwords do not match."
        elif User.objects.filter(username=username).exists():
            error = "Username already taken."
        else:
            User.objects.create_user(username=username, password=password)
            return redirect('login')
    return render(request, "chatbot/signup.html", {"error": error})


def login_view(request):
    if request.user.is_authenticated:
        return redirect('chat')
    error = None
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "").strip()
        user = authenticate(request, username=username, password=password)
        if user:
            login(request, user)
            return redirect('chat')
        error = "Invalid username or password."
    return render(request, "chatbot/login.html", {"error": error})


def logout_view(request):
    logout(request)
    return redirect('login')


@login_required(login_url='login')
def chat_page(request):
    return render(request, "chatbot/chat.html", {"username": request.user.username})


@login_required(login_url='login')
@require_POST
def chat_api(request):
    try:
        data = json.loads(request.body)
        user_message = data.get("message", "").strip()
        if not user_message:
            return JsonResponse({"error": "Empty message"}, status=400)
        reply = get_response(user_message)
        return JsonResponse({"reply": reply})
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)
